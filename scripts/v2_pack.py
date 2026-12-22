"""Put the demos of scripts/v2_generate.py into two files that training can read fast.

    python scripts/v2_pack.py --demos ~/ita_data/demos --out ~/ita_data/packed
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_policy.data import pack  # noqa: E402
from ita_sim.record import folder  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N demos")
    a = p.parse_args()
    root = Path(a.demos).expanduser()
    rows = [json.loads(x) for x in (root / "seeds.jsonl").read_text().splitlines() if x]
    seeds = sorted(r["seed"] for r in rows if r["saved"])[:a.limit or None]
    out = Path(a.out).expanduser()
    pack([folder(root, s) for s in seeds], out, a.workers)
    print(f"{len(seeds)} demos, {sum(f.stat().st_size for f in out.iterdir()) / 2**30:.2f} GB")
