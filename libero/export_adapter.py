"""Download a Tinker sampler checkpoint and package its PEFT LoRA adapter for vLLM."""
import argparse
import json
import shutil
import time
import os
from pathlib import Path
from safetensors import safe_open
from tinker_cookbook import weights

LIBERO_DIR = Path(os.environ.get("FLASH_RUA_LIBERO_DIR") or Path(__file__).resolve().parent).expanduser().resolve()

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tinker-path", required=True, help="tinker://.../sampler_weights/...")
    parser.add_argument("--out-name", required=True, help="Subdirectory name under checkpoints/")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing raw/ dir")
    args = parser.parse_args()

    ckpt_root = LIBERO_DIR / "checkpoints" / args.out_name
    raw_dir = ckpt_root / "raw"
    peft_dir = ckpt_root / "peft"

    if not args.skip_download:
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"Downloading {args.tinker_path} -> {raw_dir}...", flush=True)
        weights.download(tinker_path=args.tinker_path, output_dir=str(raw_dir))
        print(f"Downloaded in {time.time() - t0:.1f}s", flush=True)

    if peft_dir.exists():
        shutil.rmtree(peft_dir)
    peft_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((raw_dir / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = BASE_MODEL
    (peft_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy2(raw_dir / "adapter_model.safetensors", peft_dir / "adapter_model.safetensors")

    with safe_open(str(peft_dir / "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        print(f"PEFT adapter ready: {len(keys)} tensors, sample: {keys[:4]}", flush=True)
    for p in sorted(peft_dir.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
