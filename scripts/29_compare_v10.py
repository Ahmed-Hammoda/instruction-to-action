"""Compare V10 and v4a on identical unassisted episodes. Run from the project root."""
import json
from collections import Counter
from math import comb
from pathlib import Path


def read_run(folder, start):
    results = json.loads((folder / "results.json").read_text())
    if not results["skills"] or results["first_init"] != start:
        raise ValueError(f"Unexpected run in {folder}")
    rows = {}
    for line in (folder / "progress.jsonl").read_text().splitlines()[1:]:
        item = json.loads(line)
        key = tuple(json.loads(item["key"])[:4])
        if key in rows or item.get("guide") or not start <= key[2] < start + 20:
            raise ValueError(f"Duplicate, assisted or unexpected episode {key}")
        rows[key] = (int(item["success"]), int(item["obj_lift"] > 0.03))
    counts = Counter(k[3] for k in rows)
    if len(counts) != 9 or set(counts.values()) != {20}:
        raise ValueError(f"Missing or extra episodes in {folder}")
    if abs(sum(r[0] for r in rows.values()) / len(rows) - results["success_rate"]) > 1e-7:
        raise ValueError(f"Result mismatch in {folder}")
    return rows


def compare(old, new):
    if old.keys() != new.keys():
        raise ValueError("Different starts or commands")
    wins = sum(new[k][0] > old[k][0] for k in old)
    losses = sum(new[k][0] < old[k][0] for k in old)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)
    return dict(n=len(old), baseline=sum(r[0] for r in old.values()), v10=sum(r[0] for r in new.values()),
                lifts_before=sum(r[1] for r in old.values()), lifts_after=sum(r[1] for r in new.values()),
                gained=wins, lost=losses, paired_p=round(p, 5))


if __name__ == "__main__":
    root = Path("outputs/v10")
    old, new, summary = {}, {}, {}
    for start, name in [(0, "compose2_avg_v4a_a70_skills"), (20, "screen20_avg_v4a_a70")]:
        a = read_run(Path("outputs/eval") / name, start)
        b = read_run(root / f"s{start}", start)
        summary[f"s{start}"] = compare(a, b)
        old.update(a)
        new.update(b)
    summary["all"] = compare(old, new)
    for text in sorted({k[3] for k in old}):
        keys = [k for k in old if k[3] == text]
        summary[text] = compare({k: old[k] for k in keys}, {k: new[k] for k in keys})
    result = json.dumps(summary, indent=2)
    print(result)
    (root / "comparison.json").write_text(result)
