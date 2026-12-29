"""Shared action codec, prompt, and image preprocessing for Inkling-2-Mini LIBERO-Spatial."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
RENDERER_NAME = "tml_v0"
EFFORT = 0.0

RESOLUTION = 256
CHUNK = 8
ACTION_DIM = 7  # dx, dy, dz, droll, dpitch, dyaw, gripper
N_BINS = 1000
TOP_BIN = N_BINS - 1
JPEG_QUALITY = 90
CAMERAS = ("image", "wrist_image")  # third-person first, then wrist

STATS_PATH = Path(__file__).with_name("libero_action_stats.json")
_NUMBER = r"(?:0|[1-9]\d{0,2})"
_SPACED_RE = re.compile(rf"{_NUMBER}(?: {_NUMBER})*")
_INT_RE = re.compile(r"\d+")

CROP_SIZE = round(RESOLUTION * math.sqrt(0.9))  # 243 px
JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.05}


def stats_sha256(path: Path = STATS_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ActionCodec:
    """8-step x 7-dim delta action codec (0..999 space-separated integers)."""

    def __init__(self, stats_path: Path = STATS_PATH):
        stats = json.loads(stats_path.read_text())
        self.low = np.asarray(stats["min"], dtype=np.float64)
        self.high = np.asarray(stats["max"], dtype=np.float64)
        self.system_prompt = (
            "You control a Franka Panda robot arm with a parallel gripper. The first image is "
            "a third-person view and the second is from the wrist camera. Predict the next "
            f"{CHUNK} actions; each is {ACTION_DIM} numbers: dx dy dz droll dpitch dyaw gripper. "
            f"Reply with {CHUNK * ACTION_DIM} integers from 0 to {TOP_BIN} on one line, "
            f"separated by single spaces, the {CHUNK} actions in order. "
            "Reply with the numbers only."
        )

    def to_bins(self, actions: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(actions, dtype=np.float64) - self.low) / (self.high - self.low)
        return np.clip(np.rint(scaled * TOP_BIN), 0, TOP_BIN).astype(int)

    def from_bins(self, bins: np.ndarray) -> np.ndarray:
        return self.low + np.asarray(bins, dtype=np.float64) / TOP_BIN * (self.high - self.low)

    def encode(self, actions: np.ndarray) -> str:
        bins = self.to_bins(actions).reshape(-1)
        return " ".join(str(int(b)) for b in bins)

    def decode(self, text: str) -> np.ndarray:
        text = text.strip()
        if not _SPACED_RE.fullmatch(text):
            return np.zeros((0, ACTION_DIM), dtype=np.float32)
        bins = [int(tok) for tok in text.split(" ")]
        k = min(len(bins) // ACTION_DIM, CHUNK)
        if k == 0:
            return np.zeros((0, ACTION_DIM), dtype=np.float32)
        actions = self.from_bins(np.asarray(bins[: k * ACTION_DIM]).reshape(k, ACTION_DIM))
        actions[:, -1] = np.where(actions[:, -1] >= 0, 1.0, -1.0)
        return actions.astype(np.float32)

    def decode_streaming_prefix(self, partial_text: str, is_final: bool = False) -> np.ndarray:
        """Decode all complete 7-int actions already finished in a streaming token buffer.

        When is_final=False, only tokens terminated by whitespace are considered complete
        so a partial multi-digit number at the end of the buffer is never misparsed.
        """
        if is_final:
            return self.decode(partial_text)
        # Keep only up to the last whitespace so the last token is guaranteed complete
        last_ws = max(partial_text.rfind(" "), partial_text.rfind("\n"))
        if last_ws <= 0:
            return np.zeros((0, ACTION_DIM), dtype=np.float32)
        safe = partial_text[:last_ws].strip()
        if not safe:
            return np.zeros((0, ACTION_DIM), dtype=np.float32)
        return self.decode(safe)


def chunk_at(actions: np.ndarray, t: int) -> np.ndarray:
    return actions[np.minimum(np.arange(t, t + CHUNK), len(actions) - 1)]


def _shift_hue(image: Image.Image, shift: float) -> Image.Image:
    h, s, v = image.convert("HSV").split()
    rotated = (np.asarray(h).astype(int) + round(shift * 255)) % 256
    return Image.merge("HSV", (Image.fromarray(rotated.astype(np.uint8)), s, v)).convert("RGB")


def _color_jitter(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    order = rng.permutation(4)
    factors = [rng.uniform(1 - JITTER[k], 1 + JITTER[k]) for k in ("brightness", "contrast", "saturation")]
    hue = rng.uniform(-JITTER["hue"], JITTER["hue"])
    ops = [
        lambda im: ImageEnhance.Brightness(im).enhance(factors[0]),
        lambda im: ImageEnhance.Contrast(im).enhance(factors[1]),
        lambda im: ImageEnhance.Color(im).enhance(factors[2]),
        lambda im: _shift_hue(im, hue),
    ]
    for i in order:
        image = ops[i](image)
    return image


def encode_jpeg(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def prepare_image(image: np.ndarray, rng: np.random.Generator | None = None) -> str:
    if image.shape != (RESOLUTION, RESOLUTION, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected ({RESOLUTION}, {RESOLUTION}, 3) uint8, got {image.shape} {image.dtype}")
    if rng is None:
        top = left = (RESOLUTION - CROP_SIZE) // 2
    else:
        top, left = (int(x) for x in rng.integers(0, RESOLUTION - CROP_SIZE + 1, size=2))
    pil = Image.fromarray(image).crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    pil = pil.resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
    if rng is not None:
        pil = _color_jitter(pil, rng)
    jpeg = encode_jpeg(np.asarray(pil))
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def build_messages(
    instruction: str,
    image_uris: list[str],
    system_prompt: str,
    actions_text: str | None = None,
) -> list[dict]:
    content = [{"type": "image", "image": uri} for uri in image_uris]
    content.append({"type": "text", "text": f"Task: {instruction}"})
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    if actions_text is not None:
        msgs.append({"role": "assistant", "content": actions_text})
    return msgs
