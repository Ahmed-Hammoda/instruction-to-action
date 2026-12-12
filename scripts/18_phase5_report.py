"""Phase 5 report: the word-level model trained on rewordings and typos vs the Phase 3 and Phase 4 models.

    python scripts/18_phase5_report.py          # prints markdown tables (missing results are shown as "-")

Reads outputs/<model>/results.json (training), outputs/eval/<model>_<suite>/results.json (original sentences),
outputs/eval/robust_<model>[_matcher]/results.json (rewordings / typos) and outputs/eval/matcher_test.json.
"""

import json

from ita.utils import PROJECT_ROOT

EVAL = PROJECT_ROOT / "outputs" / "eval"
MODELS = {"regression_long_all": "Phase 3 (40 tasks)", "regression_all90": "Phase 4 (111 instr.)",
          "regression_lang_all90": "Phase 5 (111 instr., word-level + rewordings)"}
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f} %"


def main():
    print("Training (regression; val = original sentences of held-out demos; Phase 4 and 5 share the same val split)")
    print("| Model | params | val L1 | grip acc | best epoch | epochs run | minutes |\n|---|---|---|---|---|---|---|")
    for m, name in MODELS.items():
        r = load(PROJECT_ROOT / "outputs" / m / "results.json")
        if r:
            ours = next(v for k, v in r["models"].items() if "ours" in k)
            print(f"| {name} | {r['n_params'] / 1e6:.2f} M | {ours['l1_norm']:.4f} | {ours['grip_acc']:.3f} | "
                  f"{r['best_epoch']} | {r['epochs_run']} | {r['train_minutes']:.0f} |")

    print("\nSuccess with the original sentences (10 tasks x 20 starts per suite; LIBERO-90: 90 x 20)")
    print("| Suite | " + " | ".join(MODELS.values()) + " |\n|---|" + "---|" * len(MODELS))
    means = {m: [] for m in MODELS}
    for s in SUITES + ["libero_90"]:
        row = []
        for m in MODELS:
            r = load(EVAL / f"{m}_{s}" / "results.json")
            v = r["success_rate"] if r else None
            if s != "libero_90" and v is not None:
                means[m].append(v)
            row.append(pct(v))
        print(f"| {s.replace('libero_', '')} | " + " | ".join(row) + " |")
    print("| **mean of the 4 suites** | " + " | ".join(
        f"**{pct(sum(v) / 4)}**" if len(v) == 4 else "-" for v in means.values()) + " |")
    r = load(EVAL / "regression_lang_all90_libero_90" / "results.json")
    if r:
        pt = r["per_task"]
        with_demos = [v["success_rate"] for k, v in pt.items() if k != "51"]
        print(f"\nLIBERO-90, Phase 5 model: 89 tasks with demos {pct(sum(with_demos) / len(with_demos))}; "
              f"task 51 (no demos, '{pt['51']['instruction']}') {pt['51']['successes']}/{pt['51']['n']}")
        old = load(EVAL / "regression_all90_libero_90" / "results.json")
        if old:
            diff = sorted(((v["success_rate"] - old["per_task"][k]["success_rate"], k, v["instruction"])
                           for k, v in pt.items()), reverse=True)
            print("  biggest gains vs Phase 4: " + "; ".join(f"{i} {d:+.0%}" for d, _, i in diff[:5]))
            print("  biggest losses vs Phase 4: " + "; ".join(f"{i} {d:+.0%}" for d, _, i in diff[-5:]))

    print("\nSuccess with reworded / misspelled sentences (40 original tasks, starts 0-9; none of the sentences was "
          "trained on)")
    rows = [("regression_long_all", "Phase 3 model"), ("regression_long_all_matcher", "Phase 3 model + auto-correct"),
            ("regression_lang_all90", "Phase 5 model"),
            ("regression_lang_all90_matcher", "Phase 5 model + auto-correct")]
    print("| Test | " + " | ".join(n for _, n in rows) + " |\n|---|" + "---|" * len(rows))
    for test, label in [("hard", "hard rewordings (400)"), ("typo", "2 typos (400)"),
                        ("goalpara", "Phase 2 rewordings, Goal (300)")]:
        cells = []
        for m, _ in rows:
            r = load(EVAL / f"robust_{m}" / "results.json")
            x = r["summary"].get(test) if r else None
            if x is None:
                cells.append("-")
                continue
            c = pct(x["success"])
            if "original_same_starts" in x:
                c += f" (original {pct(x['original_same_starts'])})"
            if r["matcher"]:
                c += f", {x['refused']:.0%} refused"
            cells.append(c)
        print(f"| {label} | " + " | ".join(cells) + " |")

    mt = load(EVAL / "matcher_test.json")
    if mt:
        a = mt["40 instructions"]
        print(f"\nAuto-correct, text only (40 candidates, threshold {a['best_threshold']}): " + ", ".join(
            f"{k} {v:.0%}" for k, v in a["at_best"].items()) + " (unknown = refused)")


if __name__ == "__main__":
    main()
