"""All 5 ablation stages (Stage 0 -> Stage 4) for FlashRUA-on-Modal.

Measures real TTFT, decode time, output tokens, prompt tokens, per-action latency,
effective VLM wait time, 20 Hz real-time episode wall-clock time, and task success.
"""
import base64
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from openai import OpenAI

from robot_env import FlashRUARobot, crop_roi, encode_png


# Compact Action DSL: absolute target in cm: "m +XX +YY ZZZ g0"
# e.g. "m +00 +00 090 g0" -> x=0.00m, y=0.00m, z=0.90m, grip=0 (open)
#      "m +01 -02 082 g0" -> x=+0.01m, y=-0.02m, z=0.82m, grip=0 (open)
#      "m +01 -02 082 g1" -> close gripper at (0.01, -0.02, 0.82)
#      "m +01 -02 102 g1" -> lift to z=1.02m with gripper closed
#      "f"                -> finish
DSL_LINE_RE = re.compile(r"^m\s+([+-]\d{2})\s+([+-]\d{2})\s+(\d{3})\s+g([01])$")
DSL_GUIDED_REGEX = (
    r"(m [+-][0-9]{2} [+-][0-9]{2} [01][0-9]{2} g[01]\n){0,3}"
    r"(m [+-][0-9]{2} [+-][0-9]{2} [01][0-9]{2} g[01]|f)"
)

BASELINE_SYSTEM_PROMPT = """You control a Franka Panda robot arm in robosuite (20 Hz, world frame in metres, +z up).
Workspace:
- Table surface is at z=0.80m. The 4 cm red cube sits on the table at z=0.82m, near the center (x in [-0.03, +0.03], y in [-0.03, +0.03]).
- Cameras: 'front' looks across the table (+x toward viewer, +y right, -y left); 'wrist' looks straight down between the fingertips.
- State gives current fingertip position (x, y, z) in metres, grip (0=open, 1=closed), measured finger width (0.08m open, ~0.04m grasping cube, <0.015m closed empty), and holding (YES only if grip=1 and 0.02<=width<=0.065).

Each turn, write a brief Observation (1-2 sentences on where the red cube and gripper are) and Thought (1-2 sentences on your next step), then output ONE JSON command:
{"move": {"x": 0.00, "y": 0.00, "z": 0.90, "grip": 0}}
Follow these exact steps to pick up and lift the red cube:
Step 1: Read red_rgb_xy=(cx, cy) from the state and move directly above it at x=cx, y=cy, z=0.90 with grip=0.
Step 2: Refine alignment over red_rgb_xy=(cx, cy) at z=0.86, grip=0.
Step 3: Lower straight down onto red_rgb_xy=(cx, cy) at z=0.82, grip=0.
Step 4: Close the gripper at z=0.82 with grip=1.
Step 5: Once holding=YES, lift straight up to z=1.02 with grip=1.
Step 6: ONLY when holding=YES AND z >= 0.96, reply {"finish": true}. NEVER finish when holding=NO!"""

DSL_SYSTEM_PROMPT = """Franka Panda arm controller (robosuite, +z up, table z=0.80m, 4cm red cube at z=0.82m near x,y in [-0.03,+0.03]).
Cameras: front (+x toward viewer, +y right), wrist (straight down between fingertips).
State: x,y,z (m), g (0=open,1=closed), w (finger width m; ~0.04m=holding cube), holding (YES/NO).
Output ONLY 1 to 4 newline-separated absolute target commands in cm, or f to finish:
Format: m +XX +YY ZZZ g0  (x,y in cm with sign, z in cm 3 digits, g0=open g1=close)
Example full 4-step pick-and-lift micro-queue when cube is near center (0,0):
m +00 +00 090 g0
m +00 +00 082 g0
m +00 +00 082 g1
m +00 +00 102 g1
Example finish (ONLY when holding=YES and z>=0.96):
f
Rules:
- ALWAYS use the exact red_rgb_xy=(cx, cy) from state converted to 2-digit cm (e.g. +0.023, -0.014 -> +02 -01) for x and y!
- Batch 3-4 steps (approach z=090 g0 -> descend z=082 g0 -> grasp z=082 g1 -> lift z=102 g1) in one turn.
- If holding=NO after closing, reopen g0, adjust x,y toward the red cube, and retry.
- NEVER output f unless holding=YES and z>=0.96."""


def img_to_data_url(png_bytes: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def is_holding_proprio(st: Dict[str, float]) -> bool:
    """Pure proprioception check (no simulator object state!): closed gripper with cube-like width."""
    return bool(st["grip"] == 1 and 0.020 <= st["width"] <= 0.068)


def parse_baseline_json(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    dec = json.JSONDecoder()
    i = 0
    found = []
    while i < len(text):
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text, i)
                if isinstance(obj, dict):
                    found.append(obj)
                i = end
                continue
            except ValueError:
                pass
        i += 1
    if not found:
        return None, False
    cmd = found[-1]
    if cmd.get("finish"):
        return None, True
    mv = cmd.get("move", cmd)
    if any(k in mv for k in ("x", "y", "z", "dx", "dy", "dz")):
        return mv, False
    return None, False


def parse_dsl_line(line: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    s = line.strip()
    if s == "f":
        return None, True
    m = DSL_LINE_RE.match(s)
    if not m:
        return None, False
    x = int(m.group(1)) / 100.0
    y = int(m.group(2)) / 100.0
    z = int(m.group(3)) / 100.0
    grip = int(m.group(4))
    return {"x": x, "y": y, "z": z, "grip": grip}, False


@dataclass
class TurnMetrics:
    turn: int
    ttft_ms: float
    decode_ms: float
    total_vlm_ms: float
    effective_wait_ms: float
    prompt_tokens: int
    completion_tokens: int
    actions_executed: int
    raw_text: str


@dataclass
class EpisodeResult:
    stage: int
    stage_name: str
    task: str
    seed: int
    success: bool
    turns: int
    total_actions: int
    mean_ttft_ms: float
    mean_decode_ms: float
    mean_tokens_per_turn: float
    mean_prompt_tokens: float
    per_action_latency_ms: float
    vlm_wait_s: float
    robot_motion_s: float
    total_wall_clock_s: float
    total_prompt_tokens: int
    total_completion_tokens: int
    guard_events: List[str] = field(default_factory=list)
    turn_logs: List[Dict[str, Any]] = field(default_factory=list)


STAGE_NAMES = {
    0: "Stage 0: Baseline (mini-RUA)",
    1: "Stage 1: + Compact DSL & Guided Decoding",
    2: "Stage 2: + Prefix Cache & ROI Pruning",
    3: "Stage 3: + FP8 & N-Gram Spec Decode",
    4: "Stage 4: + Full-Duplex Stream & Proprio Guard",
}


def make_client(base_url: str) -> OpenAI:
    http_client = httpx.Client(
        timeout=httpx.Timeout(120.0, connect=10.0),
        limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=120.0),
    )
    return OpenAI(base_url=base_url, api_key="EMPTY", http_client=http_client)


def build_turn_images(robot: FlashRUARobot, stage: int, is_first_turn: bool) -> List[Dict[str, Any]]:
    front = robot.get_front_image()
    wrist = robot.get_wrist_image()
    if stage <= 1:
        f_bytes = encode_png(front, size=672)
        w_bytes = encode_png(wrist, size=512)
        return [
            {"type": "image_url", "image_url": {"url": img_to_data_url(f_bytes)}},
            {"type": "image_url", "image_url": {"url": img_to_data_url(w_bytes)}},
        ]
    else:
        if is_first_turn:
            f_bytes = encode_png(front, size=512)
            w_bytes = encode_png(wrist, size=224)
            return [
                {"type": "image_url", "image_url": {"url": img_to_data_url(f_bytes)}},
                {"type": "image_url", "image_url": {"url": img_to_data_url(w_bytes)}},
            ]
        else:
            f_roi = crop_roi(front, center_frac=(0.50, 0.56), crop_frac=0.52, out_size=224)
            w_roi = crop_roi(wrist, center_frac=(0.50, 0.55), crop_frac=0.80, out_size=224)
            f_bytes = encode_png(f_roi, size=224, jpeg=True)
            w_bytes = encode_png(w_roi, size=224, jpeg=True)
            return [
                {"type": "image_url", "image_url": {"url": img_to_data_url(f_bytes, "image/jpeg")}},
                {"type": "image_url", "image_url": {"url": img_to_data_url(w_bytes, "image/jpeg")}},
            ]


def run_episode(
    client: OpenAI,
    model_name: str,
    stage: int,
    task_name: str = "Lift",
    seed: int = 0,
    max_turns: int = 10,
    record_frames: bool = False,
) -> Tuple[EpisodeResult, Optional[FlashRUARobot]]:
    robot = FlashRUARobot(
        task_name=task_name,
        seed=seed,
        render_size=512,
        record_frames=record_frames,
    )

    use_dsl = stage >= 1
    use_prefix_and_roi = stage >= 2
    use_streaming = stage >= 4
    use_proprio_guard = stage >= 4

    sys_prompt = DSL_SYSTEM_PROMPT if use_dsl else BASELINE_SYSTEM_PROMPT
    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    pinned_init_msg: Optional[Dict[str, Any]] = None
    compact_history_lines: List[str] = []

    turn_metrics: List[TurnMetrics] = []
    guard_events: List[str] = []
    total_vlm_wait_s = 0.0
    cum_tokens = 0
    finished = False

    for turn_idx in range(1, max_turns + 1):
        st = robot.state()
        holding = "YES" if is_holding_proprio(st) else "NO"
        cube_est = robot.wrist_rgb_cube_estimate()
        cube_str = f"({cube_est[0]:+.3f}, {cube_est[1]:+.3f})" if cube_est else "not_visible_move_over_0_0"
        is_first = (turn_idx == 1)
        imgs = build_turn_images(robot, stage, is_first_turn=is_first)

        if use_dsl:
            state_txt = (
                f"Task: {robot.instruction}\n"
                f"T{turn_idx} state: x={st['x']:+.3f} y={st['y']:+.3f} z={st['z']:+.3f} g={st['grip']} w={st['width']:.3f} holding={holding} red_rgb_xy={cube_str}"
            )
        else:
            st_full = {**st, "holding": holding, "red_rgb_xy": cube_str}
            state_txt = (
                f"Task: {robot.instruction}\n"
                f"Turn {turn_idx}. Current robot state: {json.dumps(st_full)}.\n"
                f"Reply with your Observation, Thought, and ONE JSON command."
            )

        if use_prefix_and_roi:
            if is_first:
                pinned_init_msg = {
                    "role": "user",
                    "content": [{"type": "text", "text": f"Initial scene. {state_txt}"}] + imgs,
                }
                req_messages = [messages[0], pinned_init_msg]
            else:
                hist_block = "\n".join(compact_history_lines[-6:])
                cur_msg = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Recent moves:\n{hist_block}\nROI update. {state_txt}"}
                    ] + imgs,
                }
                req_messages = [messages[0], pinned_init_msg, cur_msg]
        else:
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": state_txt}] + imgs,
            })
            user_indices = [idx for idx, m in enumerate(messages) if m["role"] == "user"]
            keep_set = set(user_indices[-6:])
            req_messages = []
            for idx, m in enumerate(messages):
                if m["role"] == "user" and idx not in keep_set and isinstance(m["content"], list):
                    req_messages.append({"role": "user", "content": [m["content"][0], {"type": "text", "text": "(earlier images dropped)"}]})
                else:
                    req_messages.append(m)

        extra_body: Dict[str, Any] = {}
        if use_dsl:
            extra_body["guided_regex"] = DSL_GUIDED_REGEX

        max_toks = 56 if use_dsl else 320

        if not use_streaming:
            t0 = time.perf_counter()
            t_first: Optional[float] = None
            chunks: List[str] = []
            prompt_toks = 0
            comp_toks = 0

            stream = client.chat.completions.create(
                model=model_name,
                messages=req_messages,
                temperature=0.0,
                max_tokens=max_toks,
                stream=True,
                stream_options={"include_usage": True},
                extra_body=extra_body if extra_body else None,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(chunk.choices[0].delta.content)
                if getattr(chunk, "usage", None) is not None:
                    prompt_toks = chunk.usage.prompt_tokens or 0
                    comp_toks = chunk.usage.completion_tokens or 0

            t_end = time.perf_counter()
            if t_first is None:
                t_first = t_end

            raw_text = "".join(chunks).strip()
            ttft_ms = (t_first - t0) * 1000.0
            decode_ms = (t_end - t_first) * 1000.0
            total_vlm_ms = (t_end - t0) * 1000.0
            eff_wait_ms = total_vlm_ms
            total_vlm_wait_s += total_vlm_ms / 1000.0
            cum_tokens += comp_toks

            robot.record_vlm_wait(
                duration_s=total_vlm_ms / 1000.0,
                turn=turn_idx,
                cum_tokens=cum_tokens,
                label=f"WAITING ON VLM ({total_vlm_ms/1000.0:.2f}s)",
            )

            actions_run = 0
            if use_dsl:
                for line in raw_text.splitlines():
                    cmd, is_fin = parse_dsl_line(line)
                    if is_fin:
                        finished = True
                        break
                    if cmd is not None:
                        tgt = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
                        res = robot.execute_target(
                            tgt, cmd["grip"], turn=turn_idx, cum_tokens=cum_tokens,
                            label=line.strip(), use_proprio_guard=False,
                        )
                        actions_run += 1
                        if res["success"]:
                            finished = True
                            break
            else:
                cmd, is_fin = parse_baseline_json(raw_text)
                if is_fin:
                    finished = True
                elif cmd is not None:
                    cur_pos = np.array([robot.state()["x"], robot.state()["y"], robot.state()["z"]])
                    if "x" in cmd or "y" in cmd or "z" in cmd:
                        tgt = np.array([
                            float(cmd.get("x", cur_pos[0])),
                            float(cmd.get("y", cur_pos[1])),
                            float(cmd.get("z", cur_pos[2])),
                        ])
                    else:
                        tgt = cur_pos + np.array([
                            float(cmd.get("dx", 0.0)),
                            float(cmd.get("dy", 0.0)),
                            float(cmd.get("dz", 0.0)),
                        ])
                    grip = int(cmd.get("grip", robot.state()["grip"]))
                    res = robot.execute_target(
                        tgt, grip, turn=turn_idx, cum_tokens=cum_tokens,
                        label=f"JSON ACT {robot.action_count + 1}", use_proprio_guard=False,
                    )
                    actions_run += 1
                    if res["success"]:
                        finished = True

            if not use_prefix_and_roi:
                messages.append({"role": "assistant", "content": raw_text})
            else:
                st_after = robot.state()
                h_after = "YES" if is_holding_proprio(st_after) else "NO"
                compact_history_lines.append(
                    f"T{turn_idx}: {raw_text.replace(chr(10), ' ; ')} -> x={st_after['x']:+.3f} y={st_after['y']:+.3f} z={st_after['z']:+.3f} w={st_after['width']:.3f} h={h_after}"
                )

            turn_metrics.append(TurnMetrics(
                turn=turn_idx,
                ttft_ms=round(ttft_ms, 2),
                decode_ms=round(decode_ms, 2),
                total_vlm_ms=round(total_vlm_ms, 2),
                effective_wait_ms=round(eff_wait_ms, 2),
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                actions_executed=actions_run,
                raw_text=raw_text,
            ))

        else:
            action_q: "queue.Queue[Optional[Tuple[str, float]]]" = queue.Queue()
            stream_meta: Dict[str, Any] = {
                "t0": time.perf_counter(),
                "t_first": None,
                "t_end": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "raw_chunks": [],
                "error": None,
            }

            def _reader():
                buf = ""
                try:
                    stream = client.chat.completions.create(
                        model=model_name,
                        messages=req_messages,
                        temperature=0.0,
                        max_tokens=max_toks,
                        stream=True,
                        stream_options={"include_usage": True},
                        extra_body=extra_body if extra_body else None,
                    )
                    for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            now = time.perf_counter()
                            if stream_meta["t_first"] is None:
                                stream_meta["t_first"] = now
                            piece = chunk.choices[0].delta.content
                            stream_meta["raw_chunks"].append(piece)
                            buf += piece
                            while "\n" in buf:
                                line, buf = buf.split("\n", 1)
                                line = line.strip()
                                if line:
                                    action_q.put((line, now - stream_meta["t0"]))
                        if getattr(chunk, "usage", None) is not None:
                            stream_meta["prompt_tokens"] = chunk.usage.prompt_tokens or 0
                            stream_meta["completion_tokens"] = chunk.usage.completion_tokens or 0
                    if buf.strip():
                        action_q.put((buf.strip(), time.perf_counter() - stream_meta["t0"]))
                except Exception as exc:
                    stream_meta["error"] = str(exc)
                finally:
                    stream_meta["t_end"] = time.perf_counter()
                    action_q.put(None)

            reader_t = threading.Thread(target=_reader, daemon=True)
            reader_t.start()

            robot_clock_in_turn_s = 0.0
            turn_eff_wait_s = 0.0
            actions_run = 0
            aborted_queue = False

            while True:
                item = action_q.get()
                if item is None:
                    break
                line_str, arrival_s = item
                if aborted_queue or finished:
                    continue

                wait_s = max(0.0, arrival_s - robot_clock_in_turn_s)
                if wait_s > 0.0:
                    turn_eff_wait_s += wait_s
                    robot_clock_in_turn_s += wait_s
                    robot.record_vlm_wait(
                        duration_s=wait_s,
                        turn=turn_idx,
                        cum_tokens=cum_tokens + stream_meta["completion_tokens"],
                        label=f"STREAM TTFA ({wait_s*1000:.0f}ms)",
                    )

                cmd, is_fin = parse_dsl_line(line_str)
                if is_fin:
                    finished = True
                    continue
                if cmd is not None:
                    tgt = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
                    res = robot.execute_target(
                        tgt, cmd["grip"], turn=turn_idx,
                        cum_tokens=cum_tokens + max(7, stream_meta["completion_tokens"]),
                        label=f"STREAM: {line_str}", use_proprio_guard=use_proprio_guard,
                    )
                    actions_run += 1
                    robot_clock_in_turn_s += float(res["motion_s"])
                    if res["guard_event"]:
                        guard_events.append(str(res["guard_event"]))
                        if res["guard_event"] == "missed_grasp_abort":
                            aborted_queue = True
                    if res["success"]:
                        finished = True

            reader_t.join(timeout=30.0)
            if stream_meta["error"]:
                raise RuntimeError(f"Stream error: {stream_meta['error']}")

            t0 = stream_meta["t0"]
            t_first = stream_meta["t_first"] or stream_meta["t_end"]
            t_end = stream_meta["t_end"] or t_first
            raw_text = "".join(stream_meta["raw_chunks"]).strip()
            prompt_toks = stream_meta["prompt_tokens"]
            comp_toks = stream_meta["completion_tokens"]
            cum_tokens += comp_toks

            ttft_ms = (t_first - t0) * 1000.0
            decode_ms = (t_end - t_first) * 1000.0
            total_vlm_ms = (t_end - t0) * 1000.0
            total_vlm_wait_s += turn_eff_wait_s

            st_after = robot.state()
            h_after = "YES" if is_holding_proprio(st_after) else "NO"
            compact_history_lines.append(
                f"T{turn_idx}: {raw_text.replace(chr(10), ' ; ')} -> x={st_after['x']:+.3f} y={st_after['y']:+.3f} z={st_after['z']:+.3f} w={st_after['width']:.3f} h={h_after}"
            )

            turn_metrics.append(TurnMetrics(
                turn=turn_idx,
                ttft_ms=round(ttft_ms, 2),
                decode_ms=round(decode_ms, 2),
                total_vlm_ms=round(total_vlm_ms, 2),
                effective_wait_ms=round(turn_eff_wait_s * 1000.0, 2),
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                actions_executed=actions_run,
                raw_text=raw_text,
            ))

        if finished or robot.check_success() or robot.steps >= robot.max_steps:
            break

    success = robot.check_success()
    n_turns = max(1, len(turn_metrics))
    total_actions = max(1, sum(t.actions_executed for t in turn_metrics))
    mean_ttft = sum(t.ttft_ms for t in turn_metrics) / n_turns
    mean_decode = sum(t.decode_ms for t in turn_metrics) / n_turns
    mean_toks = sum(t.completion_tokens for t in turn_metrics) / n_turns
    mean_prompt_toks = sum(t.prompt_tokens for t in turn_metrics) / n_turns
    total_eff_wait_ms = sum(t.effective_wait_ms for t in turn_metrics)
    per_action_ms = total_eff_wait_ms / total_actions

    result = EpisodeResult(
        stage=stage,
        stage_name=STAGE_NAMES[stage],
        task=task_name,
        seed=seed,
        success=success,
        turns=len(turn_metrics),
        total_actions=sum(t.actions_executed for t in turn_metrics),
        mean_ttft_ms=round(mean_ttft, 2),
        mean_decode_ms=round(mean_decode, 2),
        mean_tokens_per_turn=round(mean_toks, 1),
        mean_prompt_tokens=round(mean_prompt_toks, 1),
        per_action_latency_ms=round(per_action_ms, 2),
        vlm_wait_s=round(total_vlm_wait_s, 3),
        robot_motion_s=round(robot.motion_sim_time_s, 3),
        total_wall_clock_s=round(total_vlm_wait_s + robot.motion_sim_time_s, 3),
        total_prompt_tokens=sum(t.prompt_tokens for t in turn_metrics),
        total_completion_tokens=sum(t.completion_tokens for t in turn_metrics),
        guard_events=guard_events,
        turn_logs=[t.__dict__ for t in turn_metrics],
    )

    if not record_frames:
        robot.close()
        return result, None
    return result, robot
