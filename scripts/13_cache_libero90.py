"""Phase 4 (Step 20): add LIBERO-90 to the feature cache, streaming (download -> DINOv2 -> delete).

Source: `jesbu1/libero_90_lerobot` (LeRobot v2.0, 3959 episodes, 73 instructions, 574k frames). It stores every
camera frame as a PNG inside the parquet files, so the raw data is 69.5 GB, more than the free disk space. This script
downloads the episodes in parallel, a bounded window ahead, encodes each one exactly like scripts/05_build_cache.py
(same DINOv2, same 4 views, same augmentation, seeded per episode) and deletes the raw parquet right after.

Conventions (checked 11 Dec on 37 episodes against lerobot/libero): images upright like lerobot/libero (no flip),
state 8-D (eef pos, axis-angle, 2 gripper joints), action 7-D in the same range, gripper -1 / +1.

Cache layout: the new episodes join `<cache_dir>/episodes/` as ep{10000 + i}.npz, with task_index = 40 + the LIBERO-90
task index, so ids 0-39 and every existing model are unchanged. `<cache_dir>/libero90_tasks.json` lists the 73
instructions (task_index 40..112), and their CLIP embeddings are appended to `<cache_dir>/lang.npz` as rows 40..112
(rows 0-39 are kept as they are; scripts/05_build_cache.py rewrites lang.npz with 40 rows, so run --text-only after it).

    python scripts/13_cache_libero90.py --limit 20     # quick test
    python scripts/13_cache_libero90.py                # all 3959 episodes (~5.5 h, limited by the download)
    python scripts/13_cache_libero90.py --text-only    # only the CLIP rows 40..112 of lang.npz

Resumable: cached episodes are skipped (and not downloaded again).
"""

import argparse
import io
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from ita.data.embed import ClipTextEncoder, DinoEncoder, cache_dir, encode_episode
from ita.utils import load_config

REPO = "jesbu1/libero_90_lerobot"
EP_OFFSET, TASK_OFFSET = 10000, 40


def download(ep: int, retries: int = 6) -> str:
    f = f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
    for k in range(retries):
        try:
            return hf_hub_download(REPO, f, repo_type="dataset")
        except Exception as e:  # noqa: BLE001  (network hiccups: wait and retry)
            if k == retries - 1:
                raise
            print(f"[download] episode {ep}: {type(e).__name__}, retry {k + 1}", flush=True)
            time.sleep(10 * (k + 1))


def delete_raw(path: str) -> None:
    """Remove the downloaded parquet: the snapshot symlink and the blob it points to."""
    blob = os.path.realpath(path)
    for p in (path, blob):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def extend_lang(cfg: dict, tasks: list[dict]) -> None:
    """lang.npz = its first 40 rows (the 4 suites) + the 73 LIBERO-90 instructions as rows 40..112."""
    path = cache_dir(cfg) / "lang.npz"
    z = np.load(path, allow_pickle=True)
    text, emb, ti = z["text"][:TASK_OFFSET], z["emb"][:TASK_OFFSET], z["task_index"][:TASK_OFFSET]
    assert (ti == np.arange(TASK_OFFSET)).all(), "lang.npz rows 0-39 must be task_index 0-39"
    tasks = sorted(tasks, key=lambda t: t["task_index"])
    assert [t["task_index"] for t in tasks] == list(range(len(tasks)))
    new = [t["task"] for t in tasks]
    e = ClipTextEncoder(cfg["encoders"]["text"], "cuda" if torch.cuda.is_available() else "cpu")(new).numpy()
    np.savez(path, text=np.array([str(t) for t in text] + new), emb=np.concatenate([emb, e.astype(np.float32)]),
             task_index=np.arange(TASK_OFFSET + len(new), dtype=np.int64))
    print(f"[l90] lang.npz: {TASK_OFFSET} + {len(new)} instructions", flush=True)


def frames(df: pd.DataFrame, col: str) -> torch.Tensor:
    """(T, 3, 256, 256) uint8 from the PNG bytes of one camera column."""
    imgs = [np.asarray(Image.open(io.BytesIO(x["bytes"])).convert("RGB")) for x in df[col]]
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="only the first N episodes (testing)")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads")
    p.add_argument("--ahead", type=int, default=96, help="max episodes downloaded ahead of the encoder (disk use)")
    p.add_argument("--keep-raw", action="store_true", help="do not delete the raw parquet files")
    p.add_argument("--text-only", action="store_true", help="only append the 73 instructions to lang.npz")
    args = p.parse_args()

    cfg = load_config()
    out = cache_dir(cfg) / "episodes"
    out.mkdir(parents=True, exist_ok=True)
    info = json.load(open(hf_hub_download(REPO, "meta/info.json", repo_type="dataset")))
    tasks = [json.loads(l) for l in open(hf_hub_download(REPO, "meta/tasks.jsonl", repo_type="dataset"))]
    (cache_dir(cfg) / "libero90_tasks.json").write_text(json.dumps(
        {"repo_id": REPO, "episode_offset": EP_OFFSET, "task_offset": TASK_OFFSET,
         "tasks": {str(TASK_OFFSET + t["task_index"]): t["task"] for t in tasks}}, indent=1))
    extend_lang(cfg, tasks)
    if args.text_only:
        return

    episodes = list(range(info["total_episodes"]))[: args.limit]
    todo = [ep for ep in episodes if not (out / f"ep{EP_OFFSET + ep:04d}.npz").exists()]
    print(f"[l90] {len(episodes)} episodes, {len(episodes) - len(todo)} already cached, {len(todo)} to do", flush=True)
    if not todo:
        return

    encoder = DinoEncoder(cfg["encoders"]["vision"], "cuda" if torch.cuda.is_available() else "cpu")
    n_views, size, seed = cfg["data"]["n_aug_views"], cfg["encoders"]["image_size"], cfg.get("seed", 0)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    queue, it = deque(), iter(todo)
    for ep in it:                                    # fill the download window
        queue.append((ep, pool.submit(download, ep)))
        if len(queue) >= args.ahead:
            break

    t0, n_frames, done = time.time(), 0, 0
    while queue:
        ep, fut = queue.popleft()
        nxt = next(it, None)
        if nxt is not None:
            queue.append((nxt, pool.submit(download, nxt)))
        path = fut.result()
        df = pd.read_parquet(path).sort_values("frame_index")
        T = len(df)
        assert (df["frame_index"].to_numpy() == np.arange(T)).all(), f"frames missing in episode {ep}"
        assert df["task_index"].nunique() == 1
        new_id = EP_OFFSET + ep
        feats = encode_episode(None, encoder, new_id, n_views, size, seed,
                               frames={"scene": frames(df, "image"), "wrist": frames(df, "wrist_image")})
        tmp = out / f"ep{new_id:04d}.tmp.npz"
        np.savez(tmp, scene=feats["scene"], wrist=feats["wrist"],
                 state=np.stack(df["state"].to_numpy()).astype(np.float32),
                 action=np.stack(df["actions"].to_numpy()).astype(np.float32),
                 task_index=np.int64(TASK_OFFSET + int(df["task_index"].iloc[0])), episode_index=np.int64(new_id))
        tmp.replace(out / f"ep{new_id:04d}.npz")
        if not args.keep_raw:
            delete_raw(path)
        done += 1
        n_frames += T
        if done % 25 == 0 or done == len(todo):
            dt = time.time() - t0
            print(f"[l90] {done}/{len(todo)} episodes | {n_frames / dt:.0f} frames/s | elapsed {dt / 60:.1f} min "
                  f"| eta {dt / done * (len(todo) - done) / 60:.0f} min", flush=True)
    pool.shutdown()
    print("[l90] done", flush=True)


if __name__ == "__main__":
    main()
