"""Modal app 'flash-rua-modal' for FlashRUA-on-Modal VLM robotics speedup benchmark.

Strictly isolated to app='flash-rua-modal' and volume='flash-rua-vol'.
All functions enforce explicit timeouts to stay well under the $5 GPU budget cap.
"""
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "flash-rua-modal"
VOL_NAME = "flash-rua-vol"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_DIR = "/vol/models/Qwen2.5-VL-7B-Instruct"
FP8_MODEL_ID = "RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic"
FP8_MODEL_DIR = "/vol/models/Qwen2.5-VL-7B-Instruct-FP8-dynamic"
RESULTS_DIR = "/vol/results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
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
        "vllm==0.8.5.post1",
        "qwen-vl-utils==0.0.10",
        "robosuite==1.5.1",
        "mujoco==3.3.7",
        "scipy",
        "openai>=1.65.0",
        "httpx>=0.28.0",
        "pillow",
        "numpy<2.0",
        "matplotlib",
        "imageio",
        "imageio-ffmpeg",
        "huggingface_hub[hf_transfer]",
    )
    .pip_install("transformers==4.51.3")
    .env({
        "MUJOCO_GL": "egl",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_V1": "1",
    })
    .add_local_dir("/workspace/flash-rua-modal", remote_path="/app")
)


def _start_vllm(
    model_path: str,
    port: int = 8000,
    enable_prefix_caching: bool = False,
    fp8: bool = False,
    ngram_spec: bool = False,
    log_path: str = "/tmp/vllm.log",
) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--served-model-name", MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", "6144" if enable_prefix_caching else "12288",
        "--gpu-memory-utilization", "0.85",
        "--limit-mm-per-prompt", "image=4" if enable_prefix_caching else "image=16",
        "--trust-remote-code",
    ]
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    if fp8:
        pass  # FP8 W8A8 dynamic quantization loaded directly from FP8_MODEL_DIR

    if ngram_spec:
        spec_cfg = json.dumps({
            "method": "ngram",
            "num_speculative_tokens": 5,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        })
        cmd.extend(["--speculative-config", spec_cfg])

    print(f"[vllm] Launching: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    # Wait for health endpoint
    import httpx
    t0 = time.perf_counter()
    deadline = t0 + 240.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_f.flush()
            tail = Path(log_path).read_text()[-4000:]
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if r.status_code == 200:
                print(f"[vllm] Ready in {time.perf_counter() - t0:.1f}s", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(2.0)

    proc.terminate()
    tail = Path(log_path).read_text()[-4000:]
    raise TimeoutError(f"vLLM did not become healthy in 240s:\n{tail}")


def _stop_vllm(proc: subprocess.Popen):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=10)
            except Exception:
                pass
    time.sleep(4.0)


@app.function(
    image=image,
    volumes={"/vol": vol},
    cpu=4,
    memory=8192,
    timeout=600,
)
def download_model() -> Dict[str, Any]:
    """Download Qwen2.5-VL-7B-Instruct to flash-rua-vol on CPU ($0 GPU cost)."""
    from huggingface_hub import snapshot_download
    t0 = time.perf_counter()
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FP8_MODEL_DIR, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
        ignore_patterns=["*.pt", "*.bin"],
    )
    fp8_dir = snapshot_download(
        repo_id=FP8_MODEL_ID,
        local_dir=FP8_MODEL_DIR,
        ignore_patterns=["*.pt", "*.bin"],
    )
    vol.commit()
    elapsed = time.perf_counter() - t0
    print(f"[download_model] Done in {elapsed:.1f}s (BF16 + FP8)", flush=True)
    return {"bf16_dir": local_dir, "fp8_dir": fp8_dir, "elapsed_s": round(elapsed, 1)}


@app.function(
    image=image,
    gpu="H100",
    volumes={"/vol": vol},
    timeout=480,
)
def smoke_test() -> Dict[str, Any]:
    """Quick smoke test: verify robosuite EGL, BF16 vLLM (Stage 0) and FP8+ngram vLLM (Stage 4)."""
    sys.path.insert(0, "/app")
    import torch
    import vllm
    from agents import make_client, run_episode

    gpu_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[smoke_test] GPU={gpu_name}, vLLM={vllm.__version__}", flush=True)

    out: Dict[str, Any] = {"gpu": gpu_name, "vllm_version": vllm.__version__, "runs": []}

    # 1. Quick Stage 0 test on Lift seed 0
    proc = _start_vllm(MODEL_DIR, enable_prefix_caching=False, fp8=False, ngram_spec=False, log_path="/tmp/vllm_s0.log")
    try:
        client = make_client("http://127.0.0.1:8000/v1")
        _ = client.chat.completions.create(model=MODEL_ID, messages=[{"role": "user", "content": "ok"}], max_tokens=4)
        r0, _ = run_episode(client, MODEL_ID, stage=0, task_name="Lift", seed=0, max_turns=10, record_frames=False)
        print(f"[smoke S0] success={r0.success} turns={r0.turns} actions={r0.total_actions} wall={r0.total_wall_clock_s}s vlm={r0.vlm_wait_s}s ttft={r0.mean_ttft_ms}ms", flush=True)
        for tl in r0.turn_logs:
            print(f"  T{tl['turn']}: ttft={tl['ttft_ms']}ms dec={tl['decode_ms']}ms toks={tl['completion_tokens']} | {tl['raw_text'][:120]}", flush=True)
        out["runs"].append(r0.__dict__)
    except Exception:
        lp = f"/tmp/vllm_{group_name}.log"
        if os.path.exists(lp):
            print("=== VLLM LOG TAIL ===\n" + Path(lp).read_text()[-3000:], flush=True)
        raise
    finally:
        _stop_vllm(proc)

    # 2. Quick Stage 4 test (FP8 + ngram + prefix cache + streaming + proprio guard) on Lift seed 0
    proc = _start_vllm(FP8_MODEL_DIR, enable_prefix_caching=True, fp8=True, ngram_spec=True, log_path="/tmp/vllm_s4.log")
    try:
        client = make_client("http://127.0.0.1:8000/v1")
        _ = client.chat.completions.create(model=MODEL_ID, messages=[{"role": "user", "content": "ok"}], max_tokens=4)
        r4, _ = run_episode(client, MODEL_ID, stage=4, task_name="Lift", seed=0, max_turns=10, record_frames=False)
        print(f"[smoke S4] success={r4.success} turns={r4.turns} actions={r4.total_actions} wall={r4.total_wall_clock_s}s vlm={r4.vlm_wait_s}s ttft={r4.mean_ttft_ms}ms guard={r4.guard_events}", flush=True)
        for tl in r4.turn_logs:
            print(f"  T{tl['turn']}: ttft={tl['ttft_ms']}ms dec={tl['decode_ms']}ms eff_wait={tl['effective_wait_ms']}ms toks={tl['completion_tokens']} | {tl['raw_text'].replace(chr(10), ' / ')}", flush=True)
        out["runs"].append(r4.__dict__)
    finally:
        _stop_vllm(proc)

    gpu_elapsed = time.perf_counter() - gpu_start
    out["gpu_seconds"] = round(gpu_elapsed, 1)
    out["est_usd"] = round(gpu_elapsed / 3600.0 * 3.95, 3)
    print(f"[smoke_test] GPU time: {gpu_elapsed:.1f}s (~${out['est_usd']})", flush=True)
    return out


@app.function(
    image=image,
    gpu="H100",
    volumes={"/vol": vol},
    timeout=900,
)
def run_stage_group(
    group_name: str,
    stages: List[int],
    tasks_seeds: List[List[Any]],
    enable_prefix_caching: bool,
    fp8: bool,
    ngram_spec: bool,
    record_video_seed: int = 0,
    record_video_task: str = "Lift",
    max_turns: int = 10,
) -> Dict[str, Any]:
    """Run a group of stages sharing the same vLLM server configuration."""
    sys.path.insert(0, "/app")
    import torch
    import vllm
    from agents import make_client, run_episode

    gpu_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[{group_name}] GPU={gpu_name}, vLLM={vllm.__version__}, stages={stages}", flush=True)

    proc = _start_vllm(
        FP8_MODEL_DIR if fp8 else MODEL_DIR,
        enable_prefix_caching=enable_prefix_caching,
        fp8=fp8,
        ngram_spec=ngram_spec,
        log_path=f"/tmp/vllm_{group_name}.log",
    )
    results = []
    try:
        client = make_client("http://127.0.0.1:8000/v1")
        # Multimodal + guided_regex warmup so vision encoder, CUDA graphs, and xgrammar are compiled before timing
        print(f"[{group_name}] Running multimodal + regex warmup...", flush=True)
        from agents import DSL_GUIDED_REGEX, img_to_data_url
        from robot_env import encode_png
        import numpy as _np
        _dummy_b = encode_png(_np.zeros((224, 224, 3), dtype=_np.uint8), size=224)
        _ = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "Warmup"},
                {"type": "image_url", "image_url": {"url": img_to_data_url(_dummy_b)}},
            ]}],
            max_tokens=8,
            temperature=0.0,
            extra_body={"guided_regex": DSL_GUIDED_REGEX} if any(s >= 1 for s in stages) else None,
        )

        for stg in stages:
            for task_name, seed in tasks_seeds:
                rec = (stg in (0, 4)) and (task_name == record_video_task) and (seed in (record_video_seed, record_video_seed + 1))
                res, robot = run_episode(
                    client=client,
                    model_name=MODEL_ID,
                    stage=stg,
                    task_name=task_name,
                    seed=seed,
                    max_turns=max_turns,
                    record_frames=rec,
                )
                results.append(res.__dict__)
                print(
                    f"[S{stg} {task_name} seed={seed}] ok={res.success} turns={res.turns} "
                    f"acts={res.total_actions} ttft={res.mean_ttft_ms}ms dec={res.mean_decode_ms}ms "
                    f"per_act={res.per_action_latency_ms}ms vlm={res.vlm_wait_s}s wall={res.total_wall_clock_s}s",
                    flush=True,
                )
                if rec and robot is not None:
                    os.makedirs(RESULTS_DIR, exist_ok=True)
                    vid_pkl = f"{RESULTS_DIR}/video_stage{stg}_{task_name}_seed{seed}.pkl"
                    with open(vid_pkl, "wb") as f:
                        pickle.dump({
                            "stage": stg,
                            "task": task_name,
                            "seed": seed,
                            "result": res.__dict__,
                            "frames": robot.frames,
                            "timeline": [seg.__dict__ for seg in robot.timeline],
                        }, f)
                    robot.close()
                    print(f"[{group_name}] Saved video timeline to {vid_pkl} ({len(robot.frames)} frames)", flush=True)
    finally:
        _stop_vllm(proc)

    gpu_elapsed = time.perf_counter() - gpu_start
    payload = {
        "group_name": group_name,
        "gpu": gpu_name,
        "vllm_version": vllm.__version__,
        "model_id": MODEL_ID,
        "server_config": {
            "enable_prefix_caching": enable_prefix_caching,
            "fp8": fp8,
            "ngram_spec": ngram_spec,
        },
        "gpu_seconds": round(gpu_elapsed, 1),
        "est_usd": round(gpu_elapsed / 3600.0 * 3.95, 3),
        "results": results,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = f"{RESULTS_DIR}/{group_name}.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    vol.commit()
    print(f"[{group_name}] Done in {gpu_elapsed:.1f}s (~${payload['est_usd']}), saved {out_json}", flush=True)
    return payload




@app.function(
    image=image,
    volumes={"/vol": vol},
    cpu=4,
    memory=8192,
    timeout=300,
)
def render_artifacts(summary: Dict[str, Any], video_task: str = "Lift", video_seed: int = 0) -> Dict[str, Any]:
    """Render side-by-side MP4 video and matplotlib ablation chart on CPU ($0 GPU cost)."""
    sys.path.insert(0, "/app")
    from render_outputs import render_ablation_chart, render_side_by_side_video

    vol.reload()
    base_pkl = f"{RESULTS_DIR}/video_stage0_{video_task}_seed{video_seed}.pkl"
    fast_pkl = f"{RESULTS_DIR}/video_stage4_{video_task}_seed{video_seed}.pkl"
    out_mp4 = f"{RESULTS_DIR}/flashrua_vs_baseline_sidebyside.mp4"
    out_png = f"{RESULTS_DIR}/flashrua_ablation_chart.png"
    out_json = f"{RESULTS_DIR}/flashrua_metrics_summary.json"

    Path(out_json).write_text(json.dumps(summary, indent=2))
    render_ablation_chart(summary, out_png)
    render_side_by_side_video(base_pkl, fast_pkl, out_mp4, fps=30)
    vol.commit()
    return {
        "mp4_bytes": Path(out_mp4).stat().st_size,
        "png_bytes": Path(out_png).stat().st_size,
        "video_seed": video_seed,
    }


@app.local_entrypoint()
def main(mode: str = "download_and_smoke"):
    if mode == "smoke_s4":
        res = run_stage_group.remote(
            group_name="smoke_s4_check",
            stages=[4],
            tasks_seeds=[["Lift", 0], ["Lift", 1]],
            enable_prefix_caching=True,
            fp8=True,
            ngram_spec=True,
            record_video_seed=-1,
        )
        print("SMOKE S4:", json.dumps(res, indent=2)[:3000])
        return
    if mode == "download":
        print(download_model.remote())
    elif mode == "smoke":
        print(json.dumps(smoke_test.remote(), indent=2))
    elif mode == "download_and_smoke":
        d = download_model.remote()
        print("Download:", d)
        s = smoke_test.remote()
        Path("/workspace/flash-rua-modal/smoke_result.json").write_text(json.dumps(s, indent=2))
        print("Smoke GPU seconds:", s["gpu_seconds"], "est USD:", s["est_usd"])
    elif mode == "full_bench":
        # 6 deterministic seeds of robosuite Lift (0..5) across all 5 ablation stages = 30 episodes
        tasks_seeds = [["Lift", s] for s in range(6)]
        fA = run_stage_group.spawn(
            group_name="groupA_bf16_nocache",
            stages=[0, 1],
            tasks_seeds=tasks_seeds,
            enable_prefix_caching=False,
            fp8=False,
            ngram_spec=False,
            record_video_seed=0,
            record_video_task="Lift",
            max_turns=10,
        )
        fB = run_stage_group.spawn(
            group_name="groupB_bf16_cache",
            stages=[2],
            tasks_seeds=tasks_seeds,
            enable_prefix_caching=True,
            fp8=False,
            ngram_spec=False,
            record_video_seed=-99,
            max_turns=10,
        )
        fC = run_stage_group.spawn(
            group_name="groupC_fp8_ngram",
            stages=[3, 4],
            tasks_seeds=tasks_seeds,
            enable_prefix_caching=True,
            fp8=True,
            ngram_spec=True,
            record_video_seed=0,
            record_video_task="Lift",
            max_turns=10,
        )
        gA, gB, gC = fA.get(), fB.get(), fC.get()
        all_eps = gA["results"] + gB["results"] + gC["results"]
        tot_s = sum(g["gpu_seconds"] for g in [gA, gB, gC])
        tot_usd = sum(g["est_usd"] for g in [gA, gB, gC])

        stage_rows = []
        base_wall = None
        for stg in range(5):
            eps = [e for e in all_eps if e["stage"] == stg]
            n = max(1, len(eps))
            m_ttft = sum(e["mean_ttft_ms"] for e in eps) / n
            m_dec = sum(e["mean_decode_ms"] for e in eps) / n
            m_toks = sum(e["mean_tokens_per_turn"] for e in eps) / n
            m_ptoks = sum(e["mean_prompt_tokens"] for e in eps) / n
            m_pact = sum(e["per_action_latency_ms"] for e in eps) / n
            m_vlm = sum(e["vlm_wait_s"] for e in eps) / n
            m_mot = sum(e["robot_motion_s"] for e in eps) / n
            m_wall = sum(e["total_wall_clock_s"] for e in eps) / n
            succ = 100.0 * sum(1 for e in eps if e["success"]) / n
            if stg == 0:
                base_wall = m_wall
            stage_rows.append({
                "stage": stg,
                "stage_name": eps[0]["stage_name"],
                "mean_ttft_ms": round(m_ttft, 2),
                "mean_decode_ms": round(m_dec, 2),
                "mean_tokens_per_turn": round(m_toks, 1),
                "mean_prompt_tokens": round(m_ptoks, 1),
                "mean_per_action_latency_ms": round(m_pact, 2),
                "mean_vlm_wait_s": round(m_vlm, 3),
                "mean_robot_motion_s": round(m_mot, 3),
                "mean_wall_clock_s": round(m_wall, 3),
                "speedup_vs_baseline": round((base_wall or m_wall) / max(0.01, m_wall), 2),
                "success_rate_pct": round(succ, 1),
            })

        vid_seed = 0
        for cand in (0, 1):
            s0_ok = any(e["stage"] == 0 and e["seed"] == cand and e["success"] for e in all_eps)
            s4_ok = any(e["stage"] == 4 and e["seed"] == cand and e["success"] for e in all_eps)
            if s0_ok and s4_ok:
                vid_seed = cand
                break

        summary = {
            "model_bf16": MODEL_ID,
            "model_fp8": FP8_MODEL_ID,
            "gpu": gA["gpu"],
            "vllm_version": gA["vllm_version"],
            "tasks_seeds": tasks_seeds,
            "num_episodes_per_stage": len(tasks_seeds),
            "video_seed": vid_seed,
            "total_gpu_seconds": round(tot_s, 1),
            "total_est_usd": round(tot_usd, 3),
            "stages": stage_rows,
            "groups": [gA, gB, gC],
        }
        Path("/workspace/flash-rua-modal/flashrua_metrics_summary.json").write_text(json.dumps(summary, indent=2))
        art = render_artifacts.remote(summary, video_task="Lift", video_seed=vid_seed)
        print("Rendered artifacts on Modal CPU:", art)
        print(f"=== FULL BENCHMARK COMPLETE: {tot_s:.1f}s H100 GPU (~USD {tot_usd:.2f}) ===")
