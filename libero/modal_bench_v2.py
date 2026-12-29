"""Modal H100 verified benchmark: Trained Inkling-2-Mini LoRA Sync Baseline vs FlashRUA on LIBERO-Spatial."""

import builtins
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

LIBERO_DIR = Path(os.environ.get("FLASH_RUA_LIBERO_DIR") or Path(__file__).resolve().parent).expanduser().resolve()
CODE_DIR = Path(__file__).resolve().parent

APP_NAME = "flash-rua-libero-tinker"
VOL_NAME = "flash-rua-vol"
BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_MODEL_DIR = "/vol/models/Inkling-2-Mini"
RESULTS_ROOT = "/vol/libero_tinker_results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("vllm/vllm-openai:nightly", add_python="3.12")
    .entrypoint([])
    .apt_install(
        "libegl1",
        "libgl1",
        "libgles2",
        "libglfw3",
        "libosmesa6",
        "libglib2.0-0",
        "ffmpeg",
        "git",
        "curl",
    )
    .pip_install(
        "hf-libero==0.1.5",
        "robosuite==1.4.0",
        "mujoco==3.3.2",
        "httpx>=0.28.0",
        "openai>=1.65.0",
        "matplotlib",
        "imageio",
        "imageio-ffmpeg",
        "huggingface_hub",
        "tinker-cookbook",
    )
    .env({
        "MUJOCO_GL": "egl",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })
    .add_local_file(str(CODE_DIR / "patch_vllm_bf16_experts.py"), remote_path="/app/patch_vllm_bf16_experts.py", copy=True)
    .run_commands('VLLM_PY=$(head -n1 $(which vllm) | sed "s/^#!//"); "$VLLM_PY" /app/patch_vllm_bf16_experts.py')
    .add_local_file(str(CODE_DIR / "codec.py"), remote_path="/app/codec.py")
    .add_local_file(str(CODE_DIR / "libero_action_stats.json"), remote_path="/app/libero_action_stats.json")
    .add_local_file(str(CODE_DIR / "merge_inkling_lora.py"), remote_path="/app/merge_inkling_lora.py")
)


def _import_libero():
    _orig = builtins.input
    builtins.input = lambda *a, **k: "N"
    try:
        from libero.libero import benchmark as libero_bench, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        return libero_bench, get_libero_path, OffScreenRenderEnv
    finally:
        builtins.input = _orig


class SimEnv:
    MAX_STEPS = 220
    SETTLE_STEPS = 10
    NOOP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    RES = 256

    def __init__(self, task_id: int, seed: int = 0):
        import mujoco
        assert mujoco.__version__ == "3.3.2", f"Expected mujoco 3.3.2, got {mujoco.__version__}"
        libero_bench, get_libero_path, OffScreenRenderEnv = _import_libero()
        bm = libero_bench.get_benchmark_dict()["libero_spatial"]()
        task = bm.get_task(task_id)
        self.task_id = task_id
        self.task_name = task.name
        self.instruction = task.language
        self.init_states = bm.get_task_init_states(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.RES, camera_widths=self.RES)
        self.env.seed(seed)
        self._rs = self.env.env
        for name, obs in self._rs._observables.items():
            if name.endswith("_image"):
                obs.set_enabled(False)
                obs.set_active(False)

    def reset(self, trial_idx: int):
        self.env.seed(0)
        self.env.reset()
        self.env.set_init_state(self.init_states[trial_idx])
        for _ in range(self.SETTLE_STEPS):
            self.env.step(list(self.NOOP))

    def step(self, action) -> bool:
        _, _, done, _ = self.env.step([float(x) for x in action])
        return bool(done)

    def observe_model_images(self):
        import numpy as np
        imgs = []
        for cam in ("agentview", "robot0_eye_in_hand"):
            frame = self._rs.sim.render(camera_name=cam, height=self.RES, width=self.RES)
            imgs.append(np.ascontiguousarray(frame[::-1, ::-1]))
        return imgs  # [third_person, wrist], rotated 180 deg to match training data

    def render_video_frame(self):
        import numpy as np
        frame = self._rs.sim.render(camera_name="agentview", height=self.RES, width=self.RES)
        # Upright for human viewing
        return np.ascontiguousarray(frame[::-1, ::-1])

    def close(self):
        self.env.close()


def _find_vllm_bin() -> str:
    b = shutil.which("vllm")
    if b:
        return b
    out = subprocess.check_output("find / -maxdepth 4 -name vllm -type f 2>/dev/null || true", shell=True, text=True)
    for line in out.splitlines():
        if line.strip():
            return line.strip()
    raise RuntimeError("vllm binary not found")


def _start_vllm(
    model_dir: str,
    served_name: str,
    enable_prefix_caching: bool,
    adapter_dir: str | None = None,
    adapter_name: str | None = None,
    port: int = 8000,
    log_path: str = "/tmp/vllm_bench.log",
) -> subprocess.Popen:
    import httpx
    vllm_bin = _find_vllm_bin()
    cmd = [
        vllm_bin, "serve", model_dir,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tensor-parallel-size", "1",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 2}',
    ]
    if adapter_dir and adapter_name:
        cmd.extend([
            "--enable-lora",
            "--max-lora-rank", "16",
            "--lora-modules", f"{adapter_name}={adapter_dir}",
        ])
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    print(f"[vllm] Launching: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 420:
        if proc.poll() is not None:
            log_f.flush()
            tail = Path(log_path).read_text()[-4000:]
            raise RuntimeError(f"vLLM exited ({proc.returncode}):\n{tail}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if r.status_code == 200:
                print(f"[vllm] Ready in {time.perf_counter() - t0:.1f}s (prefix_cache={enable_prefix_caching})", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(2.0)
    proc.terminate()
    raise TimeoutError("vLLM startup timeout")


def _stop_vllm(proc: subprocess.Popen):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass


def _build_openai_messages(instruction: str, imgs: list, codec) -> list[dict]:
    sys.path.insert(0, "/app")
    from codec import prepare_image
    uris = [prepare_image(im, rng=None) for im in imgs]
    content = [{"type": "image_url", "image_url": {"url": uri}} for uri in uris]
    content.append({"type": "text", "text": f"Task: {instruction}"})
    return [
        {"role": "system", "content": codec.system_prompt},
        {"role": "user", "content": content},
    ]



N_SAMPLES = 16
EXEC_PER_CALL = 4
SAMPLE_TEMPERATURE = 1.0
MAX_TOKENS = 160


def _parse_bins(text: str):
    """Reply text -> list of ints, or None if not in spaced-integer format."""
    import re
    text = text.strip()
    if not text or not re.fullmatch(r"(?:0|[1-9]\d{0,2})(?: (?:0|[1-9]\d{0,2}))*", text):
        return None
    return [int(t) for t in text.split(" ")]


def _complete_prefix_bins(buf: str, is_final: bool):
    """Bins of a streaming buffer, counting only whitespace-terminated tokens unless final."""
    if is_final:
        return _parse_bins(buf)
    last_ws = max(buf.rfind(" "), buf.rfind("\n"))
    if last_ws <= 0:
        return []
    b = _parse_bins(buf[:last_ws])
    return b if b is not None else None


def aggregate_median(sample_bins: list, codec, previous_gripper: float):
    """Median decoder: lower median of integer bins per number over complete (56-int) samples,
    gripper by majority of signs (tie keeps the command in force). Returns [8, 7] or None."""
    import numpy as np
    usable = [b[:56] for b in sample_bins if b is not None and len(b) >= 56]
    if not usable:
        return None
    arr = np.sort(np.stack([np.asarray(u).reshape(8, 7) for u in usable]), axis=0)
    med = arr[(len(usable) - 1) // 2]
    actions = codec.from_bins(med).astype(np.float32)
    grip_bins = np.stack([np.asarray(u).reshape(8, 7)[:, -1] for u in usable])
    grip_vals = codec.from_bins(np.pad(np.zeros((grip_bins.shape[0], 7)), ((0, 0), (0, 0))))  # dummy to keep shape
    # decode gripper bin -> value, then sign
    g_dec = codec.low[-1] + grip_bins / 999.0 * (codec.high[-1] - codec.low[-1])
    signs = np.where(g_dec >= 0, 1.0, -1.0)
    votes = signs.sum(axis=0)
    g = previous_gripper
    for i, v in enumerate(votes):
        g = 1.0 if v > 0 else -1.0 if v < 0 else g
        actions[i, -1] = g
    return actions


def _hold_actions(previous_gripper: float):
    import numpy as np
    a = np.zeros((EXEC_PER_CALL, 7), dtype=np.float32)
    a[:, -1] = previous_gripper
    return a


def _run_episode_sync(env, trial_idx, client, model_name, codec, record_video=False):
    """Sync baseline: 16 samples at T=1.0, wait for the full response, median-decode, execute 4 of 8."""
    env.reset(trial_idx)
    t_ep_start = time.perf_counter()
    step_count = 0
    vlm_calls = 0
    valid_calls = 0
    blocked_wait_s = 0.0
    sim_step_s = 0.0
    ttft_list_ms = []
    full_lat_list_ms = []
    first_action_ready_ms = []
    prompt_tokens_total = 0
    cached_tokens_total = 0
    completion_tokens_total = 0
    video_frames = []
    done = False
    gripper = -1.0
    replies_log = []
    exec_log = []

    if record_video:
        video_frames.append((0.0, env.render_video_frame(), step_count, vlm_calls, False))

    while step_count < env.MAX_STEPS and not done:
        t_obs0 = time.perf_counter()
        imgs = env.observe_model_images()
        msgs = _build_openai_messages(env.instruction, imgs, codec)
        sim_step_s += time.perf_counter() - t_obs0

        t_call0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_name,
            messages=msgs,
            max_tokens=MAX_TOKENS,
            temperature=SAMPLE_TEMPERATURE,
            n=N_SAMPLES,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "none"}},
        )
        dt = time.perf_counter() - t_call0
        blocked_wait_s += dt
        full_lat_list_ms.append(dt * 1000.0)
        ttft_list_ms.append(dt * 1000.0)  # non-streaming: first usable action only after full reply
        first_action_ready_ms.append(dt * 1000.0)
        vlm_calls += 1

        if resp.usage:
            prompt_tokens_total += resp.usage.prompt_tokens or 0
            completion_tokens_total += resp.usage.completion_tokens or 0
            det = getattr(resp.usage, "prompt_tokens_details", None)
            if det and getattr(det, "cached_tokens", None):
                cached_tokens_total += det.cached_tokens

        texts = [(c.message.content or "") for c in resp.choices]
        bins = [_parse_bins(t) for t in texts]
        agg = aggregate_median(bins, codec, gripper)
        if len(replies_log) < 3:
            replies_log.append({"texts": texts[:4], "n_complete": sum(1 for b in bins if b is not None and len(b) >= 56),
                                "agg": None if agg is None else np_round(agg)})
        if agg is None:
            actions = _hold_actions(gripper)
        else:
            valid_calls += 1
            actions = agg[:EXEC_PER_CALL]

        for act in actions:
            if step_count >= env.MAX_STEPS or done:
                break
            exec_log.append([round(float(x), 4) for x in act])
            t_s0 = time.perf_counter()
            done = env.step(act)
            gripper = float(act[-1])
            sim_step_s += time.perf_counter() - t_s0
            step_count += 1
            if record_video:
                video_frames.append((time.perf_counter() - t_ep_start, env.render_video_frame(), step_count, vlm_calls, done))

    wall_s = time.perf_counter() - t_ep_start
    out = _episode_summary(env, trial_idx, "sync_baseline", done, step_count, vlm_calls, valid_calls, blocked_wait_s,
                           sim_step_s, wall_s, ttft_list_ms, full_lat_list_ms, prompt_tokens_total, cached_tokens_total,
                           completion_tokens_total)
    out["mean_first_action_ready_ms"] = sum(first_action_ready_ms) / max(1, len(first_action_ready_ms))
    out["replies_log"] = replies_log
    out["exec_log"] = exec_log
    out["video_frames"] = video_frames if record_video else None
    return out


def np_round(a):
    return [[round(float(x), 4) for x in row] for row in a]


def _episode_summary(env, trial_idx, mode, done, step_count, vlm_calls, valid_calls, blocked_wait_s, sim_step_s, wall_s,
                     ttft_list_ms, full_lat_list_ms, prompt_tokens_total, cached_tokens_total, completion_tokens_total):
    return {
        "task_id": env.task_id,
        "task_name": env.task_name,
        "instruction": env.instruction,
        "trial": trial_idx,
        "mode": mode,
        "success": bool(done),
        "steps": step_count,
        "vlm_calls": vlm_calls,
        "valid_calls": valid_calls,
        "blocked_vlm_wait_s": blocked_wait_s,
        "sim_step_s": sim_step_s,
        "wall_s": wall_s,
        "mean_ttft_ms": sum(ttft_list_ms) / max(1, len(ttft_list_ms)),
        "mean_full_vlm_ms": sum(full_lat_list_ms) / max(1, len(full_lat_list_ms)),
        "effective_vlm_ms_per_action": (blocked_wait_s * 1000.0) / max(1, step_count),
        "effective_vlm_hz": step_count / max(1e-6, blocked_wait_s),
        "wall_control_hz": step_count / max(1e-6, wall_s),
        "prompt_tokens": prompt_tokens_total,
        "cached_tokens": cached_tokens_total,
        "completion_tokens": completion_tokens_total,
    }


class _MedianStream:
    """Streams n samples and exposes, for each action index, the median-decoded action as soon as
    every sample has produced that action (or finished)."""

    def __init__(self, client, model_name, msgs, codec, previous_gripper):
        self.client = client
        self.model_name = model_name
        self.msgs = msgs
        self.codec = codec
        self.prev_g = previous_gripper
        self.cond = threading.Condition()
        self.bufs = [""] * N_SAMPLES
        self.finished = [False] * N_SAMPLES
        self.done_all = False
        self.t0 = time.perf_counter()
        self.ttft = None
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self.error = None
        self.ready_time = {}  # action idx -> perf_counter when it became available
        self._stream = None
        self._cancelled = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancelled = True
        s = self._stream
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
        self.thread.join(timeout=2.0)

    def _run(self):
        try:
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=self.msgs,
                max_tokens=MAX_TOKENS,
                temperature=SAMPLE_TEMPERATURE,
                n=N_SAMPLES,
                stream=True,
                stream_options={"include_usage": True},
                extra_body={"chat_template_kwargs": {"reasoning_effort": "none"}},
            )
            self._stream = stream
            for chunk in stream:
                if self._cancelled:
                    break
                if getattr(chunk, "usage", None):
                    self.usage["prompt_tokens"] = chunk.usage.prompt_tokens or 0
                    self.usage["completion_tokens"] = chunk.usage.completion_tokens or 0
                    det = getattr(chunk.usage, "prompt_tokens_details", None)
                    if det and getattr(det, "cached_tokens", None):
                        self.usage["cached_tokens"] = det.cached_tokens
                for ch in (chunk.choices or []):
                    idx = ch.index if ch.index is not None else 0
                    if idx >= N_SAMPLES:
                        continue
                    if ch.delta and ch.delta.content:
                        if self.ttft is None:
                            self.ttft = (time.perf_counter() - self.t0) * 1000.0
                        self.bufs[idx] += ch.delta.content
                    if getattr(ch, "finish_reason", None):
                        self.finished[idx] = True
                with self.cond:
                    self.cond.notify_all()
        except Exception as e:
            self.error = repr(e)
        finally:
            with self.cond:
                self.finished = [True] * N_SAMPLES
                self.done_all = True
                self.cond.notify_all()

    def _sample_bins(self):
        out = []
        for i in range(N_SAMPLES):
            out.append(_complete_prefix_bins(self.bufs[i], self.finished[i]))
        return out

    def wait_action(self, i):
        """Block until median action i is decided, then return the median-decoded [8, 7] chunk (or None).

        Action i is decided once every sample has either finished or produced all 56 integers, or every
        sample has produced action i. In the latter case a sample still short of 56 integers is counted as
        if it will complete; the episode log records how many samples were complete."""
        need = 7 * (i + 1)
        with self.cond:
            while True:
                bins = []
                decided = True
                all_have_i = True
                for s in range(N_SAMPLES):
                    fin = self.finished[s]
                    b = _parse_bins(self.bufs[s]) if fin else _complete_prefix_bins(self.bufs[s], False)
                    bins.append((b, fin))
                    if not fin and not (b is not None and len(b) >= 56):
                        decided = False
                    if fin:
                        continue
                    if b is None or len(b) < need:
                        all_have_i = False
                if decided or all_have_i:
                    break
                self.cond.wait(timeout=0.005)
        if i not in self.ready_time:
            self.ready_time[i] = time.perf_counter()
        usable = []
        for b, fin in bins:
            if b is None:
                continue
            if len(b) >= 56:
                usable.append(b[:56])
            elif not fin and len(b) >= need:
                usable.append(list(b) + [0] * (56 - len(b)))
        return aggregate_median(usable, self.codec, self.prev_g)


def _run_episode_flash_rua(env, trial_idx, client, model_name, codec, lookahead_at=None, record_video=False):
    """FlashRUA: prefix caching + streaming median decoder. Action i of the median chunk is executed as soon
    as every sample has streamed it; the next call is issued right after the 4 executed actions."""
    env.reset(trial_idx)
    t_ep_start = time.perf_counter()
    step_count = 0
    vlm_calls = 0
    valid_calls = 0
    blocked_wait_s = 0.0
    sim_step_s = 0.0
    ttft_list_ms = []
    full_lat_list_ms = []
    first_action_ready_ms = []
    prompt_tokens_total = 0
    cached_tokens_total = 0
    completion_tokens_total = 0
    video_frames = []
    done = False
    gripper = -1.0
    replies_log = []

    if record_video:
        video_frames.append((0.0, env.render_video_frame(), step_count, vlm_calls, False))

    while step_count < env.MAX_STEPS and not done:
        t_obs0 = time.perf_counter()
        imgs = env.observe_model_images()
        msgs = _build_openai_messages(env.instruction, imgs, codec)
        sim_step_s += time.perf_counter() - t_obs0

        st = _MedianStream(client, model_name, msgs, codec, gripper)
        vlm_calls += 1
        executed_here = 0
        agg_final = None
        for i in range(EXEC_PER_CALL):
            if step_count >= env.MAX_STEPS or done:
                break
            t_w0 = time.perf_counter()
            agg = st.wait_action(i)
            blocked_wait_s += time.perf_counter() - t_w0
            if i == 0:
                first_action_ready_ms.append((time.perf_counter() - st.t0) * 1000.0)
            if agg is None:
                if executed_here == 0:
                    act = _hold_actions(gripper)[0]
                else:
                    break
            else:
                act = agg[i]
            t_s0 = time.perf_counter()
            done = env.step(act)
            gripper = float(act[-1])
            sim_step_s += time.perf_counter() - t_s0
            step_count += 1
            executed_here += 1
            if record_video:
                video_frames.append((time.perf_counter() - t_ep_start, env.render_video_frame(), step_count, vlm_calls, done))
        st.cancel()
        full_lat_list_ms.append((time.perf_counter() - st.t0) * 1000.0)
        ttft_list_ms.append(st.ttft if st.ttft is not None else (time.perf_counter() - st.t0) * 1000.0)
        bins = [_complete_prefix_bins(b, True) if f else _complete_prefix_bins(b, False) for b, f in zip(st.bufs, st.finished)]
        need_bins = 7 * EXEC_PER_CALL
        if any(b is not None and len(b) >= need_bins for b in bins):
            valid_calls += 1
        if len(replies_log) < 3:
            replies_log.append({"texts": [b.strip() for b in st.bufs[:4]],
                                "n_complete": sum(1 for b in bins if b is not None and len(b) >= need_bins),
                                "error": st.error})
        prompt_tokens_total += st.usage["prompt_tokens"]
        cached_tokens_total += st.usage["cached_tokens"]
        completion_tokens_total += st.usage["completion_tokens"]

    wall_s = time.perf_counter() - t_ep_start
    out = _episode_summary(env, trial_idx, "flash_rua", done, step_count, vlm_calls, valid_calls, blocked_wait_s,
                           sim_step_s, wall_s, ttft_list_ms, full_lat_list_ms, prompt_tokens_total, cached_tokens_total,
                           completion_tokens_total)
    out["mean_first_action_ready_ms"] = sum(first_action_ready_ms) / max(1, len(first_action_ready_ms))
    out["replies_log"] = replies_log
    out["video_frames"] = video_frames if record_video else None
    return out


@app.function(image=image, gpu="L4", memory=65536, volumes={"/vol": vol}, timeout=600)
def merge_model(adapter_rel_path: str, merged_rel_path: str, bf16: bool = False) -> dict:
    sys.path.insert(0, "/app")
    from merge_inkling_lora import merge_inkling2_lora, merge_inkling2_lora_bf16
    raw_dir = Path("/vol") / adapter_rel_path
    out_dir = Path("/vol") / merged_rel_path
    merge_fn = merge_inkling2_lora_bf16 if bf16 else merge_inkling2_lora
    res = merge_fn(BASE_MODEL_DIR, str(raw_dir), str(out_dir), device="cuda")
    vol.commit()
    return res


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3600)
def run_benchmark(
    model_rel_path: str = "models/Inkling-2-Mini-libero-ep3",
    tasks = None,
    trials = None,
    modes = None,
    lookahead_at = 6,
    record_tasks = None,
    record_trial: int = 0,
    run_tag: str = "full",
    record: bool = True,
):
    import openai
    import pickle

    t_gpu_start = time.perf_counter()
    if tasks is None:
        tasks = list(range(10))
    if trials is None:
        trials = [0, 1]
    if modes is None:
        modes = ["sync_baseline", "flash_rua"]
    if record_tasks is None:
        record_tasks = [tasks[0]]

    sys.path.insert(0, "/app")
    from codec import ActionCodec

    model_dir = f"/vol/{model_rel_path}"
    served_name = "libero_spatial"
    assert Path(model_dir, "config.json").exists(), f"Missing merged model at {model_dir}"
    codec = ActionCodec()

    out_dir = Path(RESULTS_ROOT) / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, list[dict]] = {}
    recorded_videos: dict[str, dict[int, list]] = {}
    rec_pairs = []

    for mode in modes:
        enable_pc = (mode != "sync_baseline")
        proc = _start_vllm(
            model_dir=model_dir,
            served_name=served_name,
            enable_prefix_caching=enable_pc,
            port=8000,
            log_path=f"/tmp/vllm_{mode}.log",
        )
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
            warm_env = SimEnv(tasks[0])
            warm_env.reset(trials[0])
            w_msgs = _build_openai_messages(warm_env.instruction, warm_env.observe_model_images(), codec)
            _w = client.chat.completions.create(
                model=served_name,
                messages=w_msgs,
                max_tokens=140,
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "none"}},
            )
            print(f"[{mode}] Warmup reply sample: {(_w.choices[0].message.content or '')[:120]}", flush=True)
            warm_env.close()

            mode_rows = []
            recorded_videos[mode] = {}
            for tid in tasks:
                env = SimEnv(tid)
                try:
                    for tr in trials:
                        if mode == "sync_baseline":
                            res = _run_episode_sync(env, tr, client, served_name, codec, record_video=False)
                        else:
                            la = lookahead_at if mode == "flash_rua" else None
                            res = _run_episode_flash_rua(env, tr, client, served_name, codec, lookahead_at=la, record_video=False)
                        res["video_frames"] = None
                        mode_rows.append(res)
                        print(
                            f"[{mode}] Task {tid} Trial {tr}: success={res['success']} steps={res['steps']} "
                            f"calls={res['vlm_calls']} wait={res['blocked_vlm_wait_s']:.2f}s wall={res['wall_s']:.2f}s "
                            f"vlm_ms/act={res['effective_vlm_ms_per_action']:.1f}ms ttft={res['mean_ttft_ms']:.1f}ms "
                            f"cached={res['cached_tokens']}/{res['prompt_tokens']}",
                            flush=True,
                        )
                finally:
                    env.close()
            all_results[mode] = mode_rows

            # Separate untimed video recording pass (does not affect benchmark metrics).
            # Record the same (task, trial) pairs in both modes, preferring pairs that succeeded.
            if record:
                if mode == "sync_baseline":
                    winners = [(r["task_id"], r["trial"]) for r in mode_rows if r["success"]]
                    rec_pairs = winners[:3] if winners else [(tasks[0], trials[0])]
                else:
                    sync_wins = {(r["task_id"], r["trial"]) for r in all_results.get("sync_baseline", []) if r["success"]}
                    fr_wins = [(r["task_id"], r["trial"]) for r in mode_rows if r["success"]]
                    both = [p for p in fr_wins if p in sync_wins]
                    if both:
                        rec_pairs = both[:3]
                    elif fr_wins:
                        rec_pairs = fr_wins[:2]
                for tid, tr in rec_pairs:
                    env = SimEnv(tid)
                    try:
                        if mode == "sync_baseline":
                            vres = _run_episode_sync(env, tr, client, served_name, codec, record_video=True)
                        else:
                            vres = _run_episode_flash_rua(env, tr, client, served_name, codec, lookahead_at=None, record_video=True)
                        recorded_videos[mode][f"{tid}_{tr}"] = {
                            "task_id": tid,
                            "trial": tr,
                            "instruction": env.instruction,
                            "success": vres["success"],
                            "steps": vres["steps"],
                            "wall_s": vres["wall_s"],
                            "frames": vres["video_frames"],
                        }
                        print(f"[{mode}] Recorded video for Task {tid} Trial {tr}: success={vres['success']} steps={vres['steps']} frames={len(vres['video_frames'] or [])}", flush=True)
                    finally:
                        env.close()
        finally:
            _stop_vllm(proc)

    gpu_elapsed_s = time.perf_counter() - t_gpu_start
    meta = {
        "run_tag": run_tag,
        "model_rel_path": model_rel_path,
        "decoder": "median of 16 samples at T=1.0, execute 4 of 8",
        "gpu_elapsed_s": gpu_elapsed_s,
        "est_h100_cost_usd": round(gpu_elapsed_s * (3.95 / 3600.0), 4),
    }
    (out_dir / "episodes.json").write_text(json.dumps({"meta": meta, "results": all_results}, indent=2))
    if any(recorded_videos[m] for m in recorded_videos):
        with open(out_dir / "recorded_videos.pkl", "wb") as f:
            pickle.dump(recorded_videos, f)
    vol.commit()
    print(f"[DONE] H100 elapsed={gpu_elapsed_s:.1f}s (est ${meta['est_h100_cost_usd']:.2f})", flush=True)
    return {"out_dir": str(out_dir), "meta": meta, "results": all_results}


@app.local_entrypoint()
def main(
    model_rel_path: str = "models/Inkling-2-Mini-libero-final",
    merge_from: str = "",
    merge_bf16: bool = False,
    tasks: str = "0,1,2,3,4,5,6,7,8,9",
    trials: str = "0,1",
    modes: str = "sync_baseline,flash_rua",
    record: bool = True,
    run_tag: str = "v2_full",
):
    if merge_from:
        mres = merge_model.remote(merge_from, model_rel_path, bf16=merge_bf16)
        print("MERGE RESULT:", mres)
    task_ids = [int(x) for x in tasks.split(",") if x.strip()]
    trial_ids = [int(x) for x in trials.split(",") if x.strip()]
    mode_list = [x.strip() for x in modes.split(",") if x.strip()]
    res = run_benchmark.remote(
        model_rel_path=model_rel_path,
        tasks=task_ids,
        trials=trial_ids,
        modes=mode_list,
        lookahead_at=None,
        record_tasks=task_ids,
        record_trial=0,
        run_tag=run_tag,
        record=record,
    )
    local_out = LIBERO_DIR / "results" / run_tag
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "episodes.json").write_text(json.dumps({"meta": res["meta"], "results": res["results"]}, indent=2))
    print(f"META: {res['meta']}")
    for mode, rows in res["results"].items():
        succ = sum(1 for r in rows if r["success"])
        mean_wait = sum(r["blocked_vlm_wait_s"] for r in rows) / len(rows)
        mean_wall = sum(r["wall_s"] for r in rows) / len(rows)
        mean_ms_act = sum(r["effective_vlm_ms_per_action"] for r in rows) / len(rows)
        print(f"=== {mode}: {succ}/{len(rows)} ({100*succ/len(rows):.1f}%) | wait={mean_wait:.2f}s | wall={mean_wall:.2f}s | vlm_ms/act={mean_ms_act:.1f}ms ===")
        for r in rows:
            lg = r.get("replies_log") or []
            if lg:
                print(f"    task {r['task_id']} trial {r['trial']} first-call samples: n_complete={lg[0]['n_complete']} texts={lg[0]['texts'][:2]}")
