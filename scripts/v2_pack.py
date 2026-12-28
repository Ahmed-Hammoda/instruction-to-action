"""Put the demos of scripts/v2_generate.py into two files that training can read fast.

    python scripts/v2_pack.py --demos ~/ita_data/demos --out ~/ita_data/packed
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_policy.data import pack  # noqa: E402
from ita_policy.held_out import is_held_out  # noqa: E402
from ita_sim.expert import HELD  # noqa: E402
from ita_sim.record import folder  # noqa: E402

def lets_go_of_a_good_grasp(path) -> bool:
    """Early second-try demos in which the planned miss held the object after all. The teacher now rejects them."""
    with np.load(path / "data.npz") as z:
        if "learn" not in z.files or z["learn"].min() > 0:
            return False
        meta, after = json.loads(str(z["meta"])), np.flatnonzero(z["learn"] == 0)[-1] + 1
        if not meta.get("miss"):                               # no planned miss: the policy drove, or the hand came with a wrong angle
            return False
        grip = z["grip"][min(after, len(z["grip"]) - 1)]
    return not meta.get("late") and HELD[0] < grip < HELD[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True, nargs="+", help="one or more folders")
    p.add_argument("--leave-out", action="store_true", help="skip the combinations of ita_policy/held_out.json (saves disk)")
    p.add_argument("--skip", type=int, nargs="*", default=[], help="seeds of broken demos that must not be used")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--quality", type=int, default=92, help="of the pictures (JPEG); 85 needs about a third less disk")
    p.add_argument("--videos", action="store_true", help="only the numbers; the pictures stay in the videos of the demos")
    p.add_argument("--limit", type=int, default=0, help="only the first N demos")
    a = p.parse_args()
    todo = []
    for d in a.demos:
        root = Path(d).expanduser()
        rows = [json.loads(x) for x in (root / "seeds.jsonl").read_text().splitlines() if x]
        todo += [folder(root, r["seed"]) for r in sorted(rows, key=lambda r: r["seed"])
                 if r["saved"] and r["seed"] not in a.skip and not (a.leave_out and is_held_out(*r["words"]))]
    todo = todo[:a.limit or None]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        bad = pool.map(lets_go_of_a_good_grasp, todo, chunksize=50)
    todo = [t for t, b in zip(todo, bad) if not b]
    print(f"{sum(bad)} demos skipped, because they let go of a good grasp", flush=True)
    out = Path(a.out).expanduser()
    pack(todo, out, a.workers, a.quality, a.videos)
    print(f"{len(todo)} demos, {sum(f.stat().st_size for f in out.iterdir()) / 2**30:.2f} GB")
