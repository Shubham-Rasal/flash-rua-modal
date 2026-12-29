"""LoRA SFT for Inkling-2-Mini on official LIBERO-Spatial demonstrations via Tinker ($0 free tier)."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import chz
import numpy as np
import pyarrow.parquet as pq
import tinker
from PIL import Image
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import conversation_to_datums
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder
from tml_renderers.renderers import Inkling2

from codec import (
    CAMERAS,
    EFFORT,
    MODEL_NAME,
    ActionCodec,
    build_messages,
    chunk_at,
    prepare_image,
    stats_sha256,
)

LIBERO_DIR = Path(os.environ.get("FLASH_RUA_LIBERO_DIR") or Path(__file__).resolve().parent).expanduser().resolve()

DATA_DIR = LIBERO_DIR / "data/pi_libero"
VAL_FRACTION = 0.05
PREFETCH_BATCHES = 2

_WORKER_STATE: dict = {}
_POOL: list[ProcessPoolExecutor] = []


def load_spatial_episodes(data_dir: Path) -> list[dict]:
    meta = data_dir / "meta"
    info = json.loads((meta / "info.json").read_text())
    entries = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    episodes = []
    for e in entries:
        task_text = e["tasks"][0]
        if not task_text.startswith("pick up the black bowl"):
            continue
        idx = e["episode_index"]
        path = data_dir / info["data_path"].format(
            episode_chunk=idx // info["chunks_size"],
            episode_index=idx,
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing parquet file: {path}")
        tbl = pq.read_table(path, columns=["actions", "frame_index"])
        actions = np.stack(tbl.column("actions").to_numpy(zero_copy_only=False)).astype(np.float32)
        episodes.append({
            "episode": idx,
            "instruction": task_text,
            "length": len(actions),
            "path": str(path),
            "actions": actions,
        })
    return episodes


def split_episodes(episodes: list[dict], val_fraction: float = VAL_FRACTION) -> tuple[list[dict], list[dict]]:
    ep_ids = sorted(e["episode"] for e in episodes)
    random.Random(0).shuffle(ep_ids)
    held_out = set(ep_ids[: max(1, round(len(ep_ids) * val_fraction))])
    train_eps = [e for e in episodes if e["episode"] not in held_out]
    val_eps = [e for e in episodes if e["episode"] in held_out]
    covered = {e["instruction"] for e in val_eps}
    for task in sorted({e["instruction"] for e in train_eps} - covered):
        first = min((e for e in train_eps if e["instruction"] == task), key=lambda e: e["episode"])
        train_eps.remove(first)
        val_eps.append(first)
    return train_eps, val_eps


def read_frame_images(path: str, t: int) -> dict[str, np.ndarray]:
    pf = pq.ParquetFile(path)
    first = 0
    for g in range(pf.metadata.num_row_groups):
        rows = pf.metadata.row_group(g).num_rows
        if t < first + rows:
            tbl = pf.read_row_group(g, columns=list(CAMERAS))
            row_idx = t - first
            return {
                cam: np.asarray(
                    Image.open(io.BytesIO(tbl.column(cam)[row_idx].as_py()["bytes"])).convert("RGB")
                )
                for cam in CAMERAS
            }
        first += rows
    raise IndexError(f"Frame {t} out of range for {path}")


def _prepare_datum(job: tuple) -> tinker.Datum:
    path, t, instruction, episode_id, actions_chunk, seed, augment = job
    if "renderer" not in _WORKER_STATE:
        _WORKER_STATE["renderer"] = Inkling2(effort=EFFORT)
        _WORKER_STATE["codec"] = ActionCodec()
    ren = _WORKER_STATE["renderer"]
    codec = _WORKER_STATE["codec"]
    imgs = read_frame_images(path, t)
    rng = np.random.default_rng([seed, episode_id, t]) if augment else None
    uris = [prepare_image(imgs[cam], rng) for cam in CAMERAS]
    msgs = build_messages(instruction, uris, codec.system_prompt, codec.encode(actions_chunk))
    datums = conversation_to_datums(
        msgs, ren, max_length=None, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    return datums[0]


def get_pool() -> ProcessPoolExecutor:
    if not _POOL:
        workers = min(4, max(1, os.cpu_count() or 2))
        _POOL.append(ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")))
    return _POOL[0]


class LiberoSpatialDataset(SupervisedDataset):
    def __init__(
        self,
        episodes: list[dict],
        batch_size: int,
        augment: bool,
        max_examples: int | None = None,
    ):
        self.episodes = episodes
        self.batch_size = batch_size
        self.augment = augment
        self.frames = [(i, t) for i, e in enumerate(episodes) for t in range(len(e["actions"]))]
        if max_examples is not None and len(self.frames) > max_examples:
            rng = random.Random(42)
            self.frames = rng.sample(self.frames, max_examples)
        self.seed = 0
        self.order = list(range(len(self.frames)))
        self._prefetch: dict[int, list[Future]] = {}

    def __len__(self) -> int:
        return math.ceil(len(self.frames) / self.batch_size)

    def set_epoch(self, seed: int = 0):
        self.seed = seed
        self._prefetch.clear()
        self.order = list(range(len(self.frames)))
        if self.augment:
            random.Random(seed).shuffle(self.order)

    def _submit_batch(self, index: int) -> list[Future]:
        start = index * self.batch_size
        end = min(start + self.batch_size, len(self.order))
        pool = get_pool()
        futs = []
        for pos in self.order[start:end]:
            ep_idx, t = self.frames[pos]
            ep = self.episodes[ep_idx]
            job = (
                ep["path"],
                t,
                ep["instruction"],
                ep["episode"],
                chunk_at(ep["actions"], t),
                self.seed,
                self.augment,
            )
            futs.append(pool.submit(_prepare_datum, job))
        return futs

    def get_batch(self, index: int) -> list[tinker.Datum]:
        futs = self._prefetch.pop(index, None)
        if futs is None:
            futs = self._submit_batch(index)
        for nxt in range(index + 1, min(len(self), index + 1 + PREFETCH_BATCHES)):
            if nxt not in self._prefetch:
                self._prefetch[nxt] = self._submit_batch(nxt)
        return [f.result() for f in futs]


@chz.chz
class LiberoSpatialDatasetBuilder(SupervisedDatasetBuilder):
    data_dir: str = str(DATA_DIR)
    batch_size: int = 256
    max_val_examples: int = 512
    stats_hash: str = stats_sha256()

    def get_renderer(self):
        return Inkling2(effort=EFFORT)

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        episodes = load_spatial_episodes(Path(self.data_dir))
        train_eps, val_eps = split_episodes(episodes)
        train_ds = LiberoSpatialDataset(train_eps, self.batch_size, augment=True)
        val_ds = LiberoSpatialDataset(val_eps, self.batch_size, augment=False, max_examples=self.max_val_examples)
        print(
            f"Loaded LIBERO-Spatial: {len(train_eps)} train eps ({len(train_ds.frames)} frames, {len(train_ds)} steps/epoch), "
            f"{len(val_eps)} val eps ({len(val_ds.frames)} eval frames)",
            flush=True,
        )
        return train_ds, val_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="spatial_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5.4e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--max-val-examples", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    if not MODEL_NAME.endswith(":free"):
        raise SystemExit(f"Refusing non-free model: {MODEL_NAME}")

    episodes = load_spatial_episodes(DATA_DIR)
    train_eps, _ = split_episodes(episodes)
    steps_per_epoch = math.ceil(sum(e["length"] for e in train_eps) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    log_path = LIBERO_DIR / "runs" / args.name
    log_path.mkdir(parents=True, exist_ok=True)
    print(f"Starting Tinker LoRA SFT: model={MODEL_NAME}, rank={args.lora_rank}, lr={args.lr}, total_steps={total_steps}, save_every={steps_per_epoch}", flush=True)

    config = train.Config(
        log_path=str(log_path),
        model_name=MODEL_NAME,
        recipe_name="flash_rua_libero_spatial",
        dataset_builder=LiberoSpatialDatasetBuilder(
            data_dir=str(DATA_DIR),
            batch_size=args.batch_size,
            max_val_examples=args.max_val_examples,
        ),
        learning_rate=args.lr,
        lr_schedule="linear",
        num_epochs=args.epochs,
        lora_rank=args.lora_rank,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        save_every=steps_per_epoch,
        rolling_save_every=25,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        submit_ahead=2,
    )
    try:
        asyncio.run(train.main(config))
    finally:
        for p in _POOL:
            p.shutdown(wait=False)


if __name__ == "__main__":
    main()
