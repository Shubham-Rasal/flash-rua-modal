import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "physical-intelligence/libero"
LIBERO_DIR = Path(os.environ.get("FLASH_RUA_LIBERO_DIR") or Path(__file__).resolve().parent).expanduser().resolve()

OUT_DIR = LIBERO_DIR / "data/pi_libero"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def dl(rel_path: str) -> str:
    target = OUT_DIR / rel_path
    if target.exists() and target.stat().st_size > 0:
        return rel_path
    hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=rel_path,
        local_dir=str(OUT_DIR),
    )
    return rel_path

def main():
    t0 = time.time()
    for m in ["meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl", "meta/stats.json"]:
        dl(m)
    info = json.loads((OUT_DIR / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (OUT_DIR / "meta/episodes.jsonl").read_text().splitlines()]
    spatial_eps = [e for e in episodes if e["tasks"][0].startswith("pick up the black bowl")]
    print(f"Found {len(spatial_eps)} libero_spatial episodes, {sum(e['length'] for e in spatial_eps)} total frames.")

    paths = [
        info["data_path"].format(
            episode_chunk=e["episode_index"] // info["chunks_size"],
            episode_index=e["episode_index"],
        )
        for e in spatial_eps
    ]

    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(dl, p) for p in paths]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 100 == 0 or done == len(paths):
                print(f"Downloaded {done}/{len(paths)} parquet files ({time.time() - t0:.1f}s)", flush=True)

    total_bytes = sum((OUT_DIR / p).stat().st_size for p in paths)
    print(f"Done! {len(paths)} files, {total_bytes / 1e6:.1f} MB in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
