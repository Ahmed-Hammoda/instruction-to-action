"""Compare unassisted models on matched starts and check the wording actually executed."""
import json
import runpy
from pathlib import Path

from ita.data.skills import parse, plan

tools = runpy.run_path(str(Path(__file__).with_name("29_compare_v10.py")))
root = Path("outputs/v11")


def check_text(folder, named):
    for line in (folder / "progress.jsonl").read_text().splitlines()[1:]:
        key = json.loads(json.loads(line)["key"])
        expected = plan(key[3])
        if named:
            expected[1::2] = [f"place {obj} {where}" for obj, where in parse(key[3])]
        if key[-1] != expected:
            raise ValueError((folder, key[-1], expected))


def summarize(a, b):
    out = tools["compare"](a, b)
    out["successes"] = out.pop("v10")
    return out


def main():
    data = {}
    for tag in ("baseline", "pure10", "original_named", "A", "B", "B_generic"):
        data[tag] = {}
        for start, old in [(0, "compose2_avg_v4a_a70_skills"), (20, "screen20_avg_v4a_a70")]:
            folder = Path("outputs/eval") / old if tag == "baseline" else root / tag / f"s{start}"
            check_text(folder, tag in {"original_named", "A", "B"})
            data[tag][start] = tools["read_run"](folder, start)
        data[tag]["all"] = {**data[tag][0], **data[tag][20]}
    base = data["baseline"]
    report = {}
    for tag, runs in data.items():
        report[tag] = {str(s): summarize(base[s], runs[s]) for s in base}
        if tag in {"A", "B"}:
            report[tag]["vs_original_named"] = summarize(data["original_named"]["all"], runs["all"])
        print(tag, *[report[tag][s]["successes"] for s in ("0", "20")], report[tag]["all"])
    per_task = {}
    for task in sorted({k[3] for k in base["all"]}):
        per_task[task] = [sum(v[0] for k, v in d["all"].items() if k[3] == task) for d in data.values()]
        print(task, per_task[task])
    (root / "comparison.json").write_text(json.dumps(dict(summary=report, order=list(data),
                                                         per_task=per_task), indent=2))


if __name__ == "__main__":
    main()
