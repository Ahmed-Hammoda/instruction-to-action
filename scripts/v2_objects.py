"""Where did all the objects stand in demos that are already made? Every scene is built again from its seed.

    python scripts/v2_objects.py --demos ~/ita_data/demos --out ~/ita_data/objects.jsonl --workers 8

One line per demo: words, positions in the robot frame at the start, and how many pixels of the fixed camera show each
object. Training uses it to ask for every object in a picture, not only for the one the demo is about. A demo counts
only when the wanted object stands exactly where it was recorded. Can be stopped and started again.
"""
import argparse
import collections
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_sim.record import folder  # noqa: E402

_env = {}


def look(job):
    """All these demos are from one room."""
    from ita_sim import EnvConfig, HouseEnv, lessons
    split, room, todo = job
    if split not in _env:
        _env[split] = HouseEnv(EnvConfig(split=split, images=False))
    env, out = _env[split], []
    env._maps = {k: v for k, v in env._maps.items() if k == room}
    for root, seed in todo:
        row = dict(demos=Path(root).name, seed=seed)
        try:
            with np.load(folder(root, seed) / "data.npz") as z:
                m, was = json.loads(str(z["meta"])), z["target_pos"][0]
            if m.get("lesson"):
                lessons.begin(env, seed, lessons.plan(seed, env, "turn" if m["lesson"] == "turn" else ""))
            else:
                env.reset(seed, room=m["room"], words=tuple(m["words"]))
            s = env.scene
            at = np.stack([s.to_base(s.centre(p)) for p in s.placed])
            row.update(words=[p.word for p in s.placed], at=at.round(4).tolist(), pixels=env._count_pixels(s.placed),
                       ok=bool(np.linalg.norm(at[0] - was) < 0.001 and env.task.command == m["command"]))
        except Exception as e:
            row.update(ok=False, why=f"{type(e).__name__}: {e}"[:150])
        out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True, nargs="+", help="folders; with :val behind it when made with --split val")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out).expanduser()
    done = {(r["demos"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs, n = [], 0
    for d in a.demos:
        d, _, split = d.partition(":") if d.endswith((":val", ":train")) else (d, "", "")
        root, rooms = Path(d).expanduser(), collections.defaultdict(list)
        for line in (root / "seeds.jsonl").read_text().splitlines():
            r = json.loads(line) if line else {}
            if r.get("saved") and (root.name, r["seed"]) not in done:
                rooms[r["room"]].append((str(root), r["seed"]))
        for room, x in rooms.items():
            x = sorted(set(x))[:a.limit or None]
            n += len(x)
            jobs += [(split or "train", room, x[i:i + 25]) for i in range(0, len(x), 25)]
    jobs.sort(key=lambda j: (j[2][0][0], j[1]))
    print(f"{len(done)} done, {n} to do", flush=True)
    t0, k, bad = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool, open(out, "a") as f:
        for i, rows in enumerate(pool.imap_unordered(look, jobs)):
            f.write("".join(json.dumps(r) + "\n" for r in rows))
            f.flush()
            k, bad = k + len(rows), bad + sum(not r["ok"] for r in rows)
            if i % 40 == 0:
                print(f"{time.strftime('%H:%M')} {k}/{n}, {bad} not the same, {(n - k) * (time.time() - t0) / k / 3600:.1f} h left", flush=True)
    print(f"OBJECTS DONE {k}, {bad} not the same", flush=True)
