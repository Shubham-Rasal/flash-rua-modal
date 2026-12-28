"""Clean robosuite Panda environment wrapper for FlashRUA-on-Modal benchmark.

Identical physics, controller, cameras, and success checks across all 5 ablation stages.
Records per-step frames and true wall-clock timeline events for side-by-side video rendering.
"""
import io
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("MUJOCO_GL", "egl")

import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from scipy.spatial.transform import Rotation


DOWN = np.diag([1.0, -1.0, -1.0])

TASKS = {
    "Lift": {
        "env_name": "Lift",
        "instruction": "Pick up the red cube from the table and lift it at least 10 cm above the table.",
    },
    "Stack": {
        "env_name": "Stack",
        "instruction": "Pick up the red cube and stack it on top of the green cube, then release it.",
    },
}


def encode_png(frame: np.ndarray, size: Optional[int] = None, jpeg: bool = False) -> bytes:
    img = Image.fromarray(np.ascontiguousarray(frame))
    if size is not None and (img.width != size or img.height != size):
        img = img.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    if jpeg:
        img.save(buf, format="JPEG", quality=85)
    else:
        img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def crop_roi(frame: np.ndarray, center_frac: Tuple[float, float], crop_frac: float = 0.5, out_size: int = 224) -> np.ndarray:
    """Tight ROI crop around a normalized (cx, cy) focus point."""
    h, w = frame.shape[:2]
    ch, cw = max(32, int(h * crop_frac)), max(32, int(w * crop_frac))
    cx, cy = int(w * center_frac[0]), int(h * center_frac[1])
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    crop = frame[y0:y0 + ch, x0:x0 + cw]
    img = Image.fromarray(np.ascontiguousarray(crop)).resize((out_size, out_size), Image.LANCZOS)
    return np.asarray(img)


@dataclass
class TimelineSegment:
    """One segment of true wall-clock time for video rendering."""
    kind: str            # "wait_vlm" or "motion"
    duration_s: float    # true wall-clock duration in seconds
    turn: int
    action_idx: int
    label: str
    cum_tokens: int
    frame_indices: List[int] = field(default_factory=list)


class FlashRUARobot:
    """Fixed-base Panda arm in robosuite with smooth setpoint tracking and wall-clock recording."""

    dt = 0.05  # 20 Hz control

    def __init__(
        self,
        task_name: str = "Lift",
        seed: int = 0,
        render_size: int = 512,
        record_frames: bool = False,
        speed: float = 0.45,
        max_steps: int = 400,
    ):
        assert task_name in TASKS, f"Unknown task {task_name}"
        self.task_name = task_name
        self.instruction = TASKS[task_name]["instruction"]
        self.seed = seed
        self.render_size = render_size
        self.record_frames = record_frames
        self.speed = speed
        self.max_steps = max_steps

        np.random.seed(seed)
        ctrl_cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
        self.env = suite.make(
            env_name=TASKS[task_name]["env_name"],
            robots="Panda",
            controller_configs=ctrl_cfg,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            use_object_obs=False,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=render_size,
            camera_widths=render_size,
            control_freq=20,
            horizon=max_steps + 100,
            ignore_done=True,
        )
        self.env.reset()
        # Deterministic seed reset
        np.random.seed(seed)
        self.obs = self.env.reset()

        # Open gripper cleanly at start
        for _ in range(12):
            self.obs, _, _, _ = self.env.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=float))

        self.setpoint = np.array(self.obs["robot0_eef_pos"], dtype=float).copy()
        self.grip = -1.0
        self.settled = 20
        self.steps = 0
        self.motion_sim_time_s = 0.0
        self.turn = 0
        self.action_count = 0

        # Find fingertip pad geoms for accurate gripper width measurement
        sim = self.env.sim
        self.pad_ids = [
            i for i in range(sim.model.ngeom)
            if "finger" in (sim.model.geom_id2name(i) or "") and "pad" in (sim.model.geom_id2name(i) or "")
        ]
        if len(self.pad_ids) < 2:
            self.pad_ids = [
                i for i in range(sim.model.ngeom)
                if "finger" in (sim.model.geom_id2name(i) or "") and "col" in (sim.model.geom_id2name(i) or "")
            ][:2]

        # Base frame rotation
        self.base_frame = np.eye(3)
        self.frames: List[np.ndarray] = []
        self.timeline: List[TimelineSegment] = []
        self._capture_frame()

    def _capture_frame(self) -> int:
        if not self.record_frames:
            return -1
        # agentview in robosuite is upside down, flip vertically
        frame = self.obs["agentview_image"][::-1].copy()
        # Resize to 512x512 if needed
        if frame.shape[0] != 512:
            frame = np.asarray(Image.fromarray(frame).resize((512, 512), Image.LANCZOS))
        self.frames.append(frame)
        return len(self.frames) - 1

    def get_front_image(self) -> np.ndarray:
        return self.obs["agentview_image"][::-1].copy()

    def get_wrist_image(self) -> np.ndarray:
        return self.obs["robot0_eye_in_hand_image"][::-1].copy()

    def gripper_width(self) -> float:
        if len(self.pad_ids) >= 2:
            p0 = np.array(self.env.sim.data.geom_xpos[self.pad_ids[0]], dtype=float)
            p1 = np.array(self.env.sim.data.geom_xpos[self.pad_ids[1]], dtype=float)
            return float(np.linalg.norm(p1 - p0))
        qpos = self.obs.get("robot0_gripper_qpos", np.array([0.04, -0.04]))
        return float(abs(qpos[0] - qpos[1]))

    def state(self) -> Dict[str, float]:
        pos = self.obs["robot0_eef_pos"]
        return {
            "x": round(float(pos[0]), 3),
            "y": round(float(pos[1]), 3),
            "z": round(float(pos[2]), 3),
            "grip": 1 if self.grip > 0 else 0,
            "width": round(self.gripper_width(), 3),
        }


    def _raycast_red_from_camera(self, img: np.ndarray, cam_name: str) -> Optional[Tuple[float, float]]:
        h, w = img.shape[:2]
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)
        mask = (r > 120.0) & (r > 1.65 * g) & (r > 1.65 * b)
        if int(mask.sum()) < 20:
            return None
        ys, xs = np.where(mask)
        u = float(xs.mean())
        v = float(ys.mean())
        cam_id = self.env.sim.model.camera_name2id(cam_name)
        fovy_deg = float(self.env.sim.model.cam_fovy[cam_id])
        f_px = 0.5 * h / math.tan(math.radians(fovy_deg) / 2.0)
        ray_cam = np.array([(u - w / 2.0) / f_px, -(v - h / 2.0) / f_px, -1.0], dtype=float)
        cam_pos = np.array(self.env.sim.data.get_camera_xpos(cam_name), dtype=float)
        cam_mat = np.array(self.env.sim.data.get_camera_xmat(cam_name), dtype=float).reshape(3, 3)
        ray_world = cam_mat @ ray_cam
        if abs(ray_world[2]) < 1e-4:
            return None
        t = (0.825 - cam_pos[2]) / ray_world[2]
        if t <= 0 or t > 2.5:
            return None
        hit = cam_pos + t * ray_world
        if abs(hit[0]) > 0.25 or abs(hit[1]) > 0.25:
            return None
        return (round(float(hit[0]), 3), round(float(hit[1]), 3))

    def wrist_rgb_cube_estimate(self) -> Optional[Tuple[float, float]]:
        """Pure-RGB calibrated camera red-cube (x, y) estimate (no simulator object state).
        Checks wrist RGB first, falls back to front RGB camera raycast onto table plane z=0.825m.
        """
        est = self._raycast_red_from_camera(self.get_wrist_image(), "robot0_eye_in_hand")
        if est is not None:
            return est
        return self._raycast_red_from_camera(self.get_front_image(), "agentview")

    def check_success(self) -> bool:
        return bool(self.env._check_success())

    def record_vlm_wait(self, duration_s: float, turn: int, cum_tokens: int, label: str = ""):
        if not self.record_frames or duration_s <= 0:
            return
        idx = len(self.frames) - 1
        self.timeline.append(TimelineSegment(
            kind="wait_vlm",
            duration_s=duration_s,
            turn=turn,
            action_idx=self.action_count,
            label=label or f"WAITING ON VLM ({duration_s:.2f}s)",
            cum_tokens=cum_tokens,
            frame_indices=[idx],
        ))

    def execute_target(
        self,
        target_xyz: np.ndarray,
        grip: int,
        turn: int,
        cum_tokens: int,
        label: str = "",
        use_proprio_guard: bool = False,
        timeout_steps: int = 35,
    ) -> Dict[str, object]:
        """Smoothly drive EEF to target_xyz and gripper state (0=open, 1=close).
        Returns execution summary and whether the proprioceptive guard triggered.
        """
        target_xyz = np.clip(
            np.asarray(target_xyz, dtype=float),
            np.array([-0.30, -0.30, 0.80]),
            np.array([0.30, 0.30, 1.20]),
        )
        grip_cmd = 1.0 if grip > 0 else -1.0
        grip_changed = (grip_cmd != self.grip)
        self.action_count += 1
        seg_frames: List[int] = []
        guard_event = None
        steps_taken = 0
        idle_count = 0
        prev_pos = np.array(self.obs["robot0_eef_pos"], dtype=float)
        prev_w = self.gripper_width()

        for step_i in range(timeout_steps):
            if self.steps >= self.max_steps:
                break
            pos = np.array(self.obs["robot0_eef_pos"], dtype=float)
            gap = target_xyz - self.setpoint
            stride = self.speed * self.dt
            dist = float(np.linalg.norm(gap))
            if dist <= stride:
                self.setpoint = target_xyz.copy()
            else:
                self.setpoint = self.setpoint + gap * (stride / dist)

            error = self.setpoint - pos
            move = np.clip(error / 0.05, -1.0, 1.0)

            # Keep gripper pointing straight down
            R = Rotation.from_quat(self.obs["robot0_eef_quat"]).as_matrix()
            rot_err = Rotation.from_matrix(DOWN @ R.T).as_rotvec()
            turn_cmd = np.clip(rot_err / 0.5, -0.4, 0.4)

            if grip_cmd != self.grip:
                self.settled = 0
            else:
                self.settled += 1
            self.grip = grip_cmd

            action = np.concatenate([move, turn_cmd, [grip_cmd]])
            self.obs, _, _, _ = self.env.step(action)
            self.steps += 1
            steps_taken += 1
            self.motion_sim_time_s += self.dt
            fidx = self._capture_frame()
            if fidx >= 0:
                seg_frames.append(fidx)

            new_pos = np.array(self.obs["robot0_eef_pos"], dtype=float)
            new_w = self.gripper_width()
            pos_err = float(np.linalg.norm(target_xyz - new_pos))
            moved = float(np.linalg.norm(new_pos - prev_pos))
            w_delta = abs(new_w - prev_w)

            # Standard arrival check
            fingers_done = (not grip_changed) or (self.settled >= (8 if use_proprio_guard else 12))
            if pos_err <= 0.012 and fingers_done:
                if use_proprio_guard and grip_cmd > 0:
                    # 0-ms proprioceptive grasp verification
                    if 0.020 <= new_w <= 0.068:
                        guard_event = "grasp_confirmed"
                    elif new_w < 0.015:
                        guard_event = "missed_grasp_abort"
                break

            # Early stall / grasp settle guard (Stage 4)
            if moved < 0.0008 and w_delta < 0.0005:
                idle_count += 1
            else:
                idle_count = 0

            if use_proprio_guard and grip_changed and grip_cmd > 0 and step_i >= 5:
                # Finger width stabilized around object (cube is ~0.04m)
                if 0.022 <= new_w <= 0.065 and w_delta < 0.0008 and pos_err <= 0.018:
                    guard_event = "grasp_confirmed_early"
                    break
                if new_w < 0.014 and w_delta < 0.0005 and pos_err <= 0.018:
                    guard_event = "missed_grasp_abort"
                    break

            if idle_count >= (5 if use_proprio_guard else 8):
                if use_proprio_guard:
                    guard_event = "stall_early_exit"
                break

            prev_pos = new_pos
            prev_w = new_w

        if self.record_frames and seg_frames:
            self.timeline.append(TimelineSegment(
                kind="motion",
                duration_s=steps_taken * self.dt,
                turn=turn,
                action_idx=self.action_count,
                label=label or f"ACT {self.action_count}",
                cum_tokens=cum_tokens,
                frame_indices=seg_frames,
            ))

        return {
            "steps": steps_taken,
            "motion_s": round(steps_taken * self.dt, 3),
            "state": self.state(),
            "success": self.check_success(),
            "guard_event": guard_event,
        }

    def close(self):
        self.env.close()
