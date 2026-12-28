"""Write ita_sim/trained_v3.json: which arm was trained on which task, so that the test knows what is really new.

    python scripts/v3_trained.py first/seeds.jsonl part1/seeds.jsonl part2/seeds.jsonl part3/seeds.jsonl     (also .gz)
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARMS = ("franka", "ur5e", "crx5", "iiwa", "xarm7", "so101")               # as in ita_sim.arms, which needs MuJoCo

found, n = defaultdict(set), 0
for name in sys.argv[1:]:
    with (gzip.open if name.endswith(".gz") else open)(name, "rt", encoding="utf8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                                 # half a line after a power cut
                continue
            if r.get("saved") and not r.get("case"):
                a, b, relation = r["words"]
                found["|".join((a, b or "", relation))].add(ARMS.index(r.get("arm", "franka")))
                n += 1
out = {k: "".join(map(str, sorted(v))) for k, v in sorted(found.items())}
(ROOT / "ita_sim/trained_v3.json").write_text(json.dumps(out, indent=0) + "\n", encoding="utf8")
print(f"{n} demos of single tasks, {len(out)} different tasks")
