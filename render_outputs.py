"""Render the real-time 1280x720 30fps side-by-side comparison MP4 video
and the matplotlib Stage 0 -> Stage 4 ablation chart PNG.
"""
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _sample_panel_state(data: Dict[str, Any], t_s: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    frames: List[np.ndarray] = data["frames"]
    timeline: List[Dict[str, Any]] = data["timeline"]
    res: Dict[str, Any] = data["result"]
    total_s = float(res["total_wall_clock_s"])

    if t_s >= total_s:
        return frames[-1], {
            "done": True,
            "success": bool(res["success"]),
            "t_show": total_s,
            "waiting": False,
            "status": "DONE" if res["success"] else "ENDED",
            "turn": res["turns"],
            "actions": res["total_actions"],
            "cum_tokens": res["total_completion_tokens"],
            "per_act_ms": res["per_action_latency_ms"],
        }

    acc = 0.0
    for seg in timeline:
        dur = max(1e-4, float(seg["duration_s"]))
        if t_s <= acc + dur:
            frac = (t_s - acc) / dur
            fidxs = seg["frame_indices"]
            fi = fidxs[min(len(fidxs) - 1, int(frac * len(fidxs)))]
            return frames[fi], {
                "done": False,
                "success": bool(res["success"]),
                "t_show": t_s,
                "waiting": seg["kind"] == "wait_vlm",
                "status": seg["label"],
                "turn": seg["turn"],
                "actions": seg["action_idx"],
                "cum_tokens": seg["cum_tokens"],
                "per_act_ms": res["per_action_latency_ms"],
            }
        acc += dur

    return frames[-1], {
        "done": True,
        "success": bool(res["success"]),
        "t_show": total_s,
        "waiting": False,
        "status": "DONE",
        "turn": res["turns"],
        "actions": res["total_actions"],
        "cum_tokens": res["total_completion_tokens"],
        "per_act_ms": res["per_action_latency_ms"],
    }


def render_side_by_side_video(
    baseline_pkl: str,
    flashrua_pkl: str,
    out_mp4: str,
    fps: int = 30,
):
    with open(baseline_pkl, "rb") as f:
        base_data = pickle.load(f)
    with open(flashrua_pkl, "rb") as f:
        fast_data = pickle.load(f)

    base_total = float(base_data["result"]["total_wall_clock_s"])
    fast_total = float(fast_data["result"]["total_wall_clock_s"])
    speedup = base_total / max(0.01, fast_total)

    vid_duration = max(base_total, fast_total) + 2.0
    n_frames = int(math.ceil(vid_duration * fps))

    W, H = 1280, 720
    panel_size = 544
    left_x, right_x = 48, 688
    panel_y = 66

    f_title = _load_font(22, bold=True)
    f_badge = _load_font(22, bold=True)
    f_hud_lg = _load_font(24, bold=True)
    f_hud = _load_font(15, bold=False)
    f_hud_b = _load_font(16, bold=True)

    writer = imageio.get_writer(
        out_mp4,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=16,
    )

    for fi in range(n_frames):
        t_s = fi / float(fps)
        canvas = Image.new("RGB", (W, H), (14, 17, 23))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W, 56], fill=(20, 24, 34))
        draw.text((24, 15), "FlashRUA on Modal H100  |  True 1x Wall-Clock Comparison (Qwen2.5-VL-7B, robosuite Lift)", fill=(240, 244, 250), font=f_title)
        draw.line([(0, 56), (W, 56)], fill=(45, 55, 72), width=2)

        l_frame, l_st = _sample_panel_state(base_data, t_s)
        r_frame, r_st = _sample_panel_state(fast_data, t_s)

        for side, px, frame, st, accent, title_txt in [
            ("left", left_x, l_frame, l_st, (239, 68, 68), "BASELINE (mini-RUA · BF16 · Sync JSON)"),
            ("right", right_x, r_frame, r_st, (16, 185, 129), "FLASHRUA (FP8 · N-Gram · Prefix+ROI · Stream)"),
        ]:
            img = Image.fromarray(frame).resize((panel_size, panel_size), Image.BILINEAR)
            if st["waiting"] and side == "left":
                arr = (np.asarray(img, dtype=np.float32) * 0.78).astype(np.uint8)
                img = Image.fromarray(arr)
            canvas.paste(img, (px, panel_y))

            border_col = (16, 185, 129) if (st["done"] and st["success"]) else (accent if st["waiting"] else (60, 72, 92))
            draw.rectangle([px - 2, panel_y - 2, px + panel_size + 2, panel_y + panel_size + 2], outline=border_col, width=3)

            draw.rectangle([px + 10, panel_y + 10, px + panel_size - 10, panel_y + 42], fill=(14, 17, 23))
            draw.text((px + 18, panel_y + 17), title_txt, fill=accent, font=f_hud_b)

            if st["done"]:
                if side == "right":
                    badge_txt = f"DONE  ·  {speedup:.1f}x FASTER  ({fast_total:.2f}s)"
                    bg_col = (6, 95, 70)
                    fg_col = (236, 253, 245)
                else:
                    badge_txt = f"DONE  ({base_total:.2f}s)" if st["success"] else f"ENDED ({base_total:.2f}s)"
                    bg_col = (51, 65, 85)
                    fg_col = (241, 245, 249)
                draw.rectangle([px + 24, panel_y + panel_size - 64, px + panel_size - 24, panel_y + panel_size - 16], fill=bg_col, outline=fg_col, width=2)
                draw.text((px + 42, panel_y + panel_size - 52), badge_txt, fill=fg_col, font=f_badge)
            elif st["waiting"]:
                pill_bg = (127, 29, 29) if side == "left" else (30, 58, 138)
                draw.rectangle([px + 24, panel_y + panel_size - 58, px + panel_size - 24, panel_y + panel_size - 16], fill=pill_bg)
                draw.text((px + 38, panel_y + panel_size - 47), st["status"], fill=(254, 242, 242), font=f_hud_b)
            else:
                draw.rectangle([px + 24, panel_y + panel_size - 52, px + panel_size - 24, panel_y + panel_size - 16], fill=(15, 23, 42))
                draw.text((px + 38, panel_y + panel_size - 43), f"EXECUTING: {st['status'][:34]}", fill=(167, 243, 208) if side == "right" else (226, 232, 240), font=f_hud)

            by = panel_y + panel_size + 14
            draw.rectangle([px, by, px + panel_size, H - 14], fill=(22, 27, 38), outline=(45, 55, 72), width=1)
            hz = 1000.0 / max(1.0, float(st["per_act_ms"]))
            draw.text((px + 14, by + 10), f"Wall Clock: {st['t_show']:05.2f}s", fill=(248, 250, 252), font=f_hud_lg)
            draw.text((px + 310, by + 16), f"Turn: {st['turn']}   Actions: {st['actions']}", fill=(203, 213, 225), font=f_hud_b)
            draw.text(
                (px + 14, by + 48),
                f"Output Tokens: {st['cum_tokens']}   |   VLM/Action: {st['per_act_ms']:.0f} ms ({hz:.1f} Hz)",
                fill=(148, 163, 184),
                font=f_hud,
            )

        draw.line([(W // 2, 56), (W // 2, H)], fill=(45, 55, 72), width=2)
        writer.append_data(np.asarray(canvas))

    writer.close()
    print(f"[render] Saved {out_mp4} ({n_frames} frames, {vid_duration:.2f}s, {speedup:.2f}x speedup)", flush=True)


def render_ablation_chart(summary: Dict[str, Any], out_png: str):
    stages = summary["stages"]
    labels = [
        "Stage 0\nBaseline\n(mini-RUA)",
        "Stage 1\n+ Compact DSL\n& Guided Regex",
        "Stage 2\n+ Prefix Cache\n& ROI Pruning",
        "Stage 3\n+ FP8 & N-Gram\nSpec Decode",
        "Stage 4\n+ Full-Duplex\n& Proprio Guard",
    ]
    wall_s = [s["mean_wall_clock_s"] for s in stages]
    vlm_s = [s["mean_vlm_wait_s"] for s in stages]
    mot_s = [s["mean_robot_motion_s"] for s in stages]
    per_act_ms = [s["mean_per_action_latency_ms"] for s in stages]
    speedups = [s["speedup_vs_baseline"] for s in stages]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=160)
    fig.patch.set_facecolor("#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b26")
        ax.grid(axis="y", color="#2d3748", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    x = np.arange(len(stages))
    width = 0.58

    ax1.bar(x, mot_s, width, label="20 Hz Robot Motion (s)", color="#3b82f6", edgecolor="#1e293b")
    ax1.bar(x, vlm_s, width, bottom=mot_s, label="Blocked VLM Wait (s)", color="#f97316", edgecolor="#1e293b")
    ax1.set_title("Episode Wall-Clock Time Across Stages (Lower = Faster)", fontsize=12, fontweight="bold", pad=12, color="#f8fafc")
    ax1.set_ylabel("Mean Episode Wall-Clock Time (seconds)", fontsize=10, color="#cbd5e1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, color="#e2e8f0")
    ax1.set_ylim(0, max(wall_s) * 1.24)
    ax1.legend(loc="upper right", frameon=True, facecolor="#0e1117", edgecolor="#334155", fontsize=9)

    for i, (tot, sp) in enumerate(zip(wall_s, speedups)):
        tag = f"{tot:.2f}s\n({sp:.1f}x)" if i > 0 else f"{tot:.2f}s\n(1.0x)"
        ax1.text(i, tot + max(wall_s) * 0.025, tag, ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color="#10b981" if i == len(stages) - 1 else "#f8fafc")

    colors = ["#ef4444", "#f59e0b", "#eab308", "#06b6d4", "#10b981"]
    ax2.bar(x, per_act_ms, width, color=colors, edgecolor="#1e293b")
    ax2.set_title("Effective VLM Wait per Robot Action (ms)", fontsize=12, fontweight="bold", pad=12, color="#f8fafc")
    ax2.set_ylabel("Mean VLM Latency per Action (ms)", fontsize=10, color="#cbd5e1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, color="#e2e8f0")
    ax2.set_ylim(0, max(per_act_ms) * 1.24)

    base_act = per_act_ms[0]
    for i, ms in enumerate(per_act_ms):
        red = base_act / max(1.0, ms)
        tag = f"{ms:.0f} ms\n({red:.1f}x)" if i > 0 else f"{ms:.0f} ms\n(1.0x)"
        ax2.text(i, ms + max(per_act_ms) * 0.025, tag, ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color="#10b981" if i == len(stages) - 1 else "#f8fafc")

    fig.suptitle(
        f"FlashRUA on Modal H100 Ablation — Qwen2.5-VL-7B on robosuite Lift ({summary['num_episodes_per_stage']} seeds/stage)",
        fontsize=13.5, fontweight="bold", color="#ffffff", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[render] Saved {out_png}", flush=True)
