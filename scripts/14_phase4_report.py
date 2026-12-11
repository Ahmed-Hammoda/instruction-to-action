"""Markdown tables of Phase 4: the regression policy trained on the 40 tasks + LIBERO-90 (outputs/regression_all90)
against the Phase 3 regression policy trained on the 40 tasks only (outputs/regression_long_all), same starts.

    python scripts/14_phase4_report.py          # prints the tables (pasted into EXPERIMENTS.md)
"""

import json

import numpy as np

from ita.utils import PROJECT_ROOT

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
EVAL = PROJECT_ROOT / "outputs" / "eval"
NO_DEMOS = 51            # LIBERO-90 simulator task without any demonstration in the dataset


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(x):
    return "–" if x is None else f"{100 * x:.1f} %"


def main():
    p4 = {s: load(EVAL / f"regression_all90_{s}" / "results.json") for s in SUITES + ["libero_90"]}
    p3 = {s: load(EVAL / f"regression_long_all_{s}" / "results.json") for s in SUITES}
    t4 = load(PROJECT_ROOT / "outputs" / "regression_all90" / "results.json")
    t3 = load(PROJECT_ROOT / "outputs" / "regression_long_all" / "results.json")

    print("Training (regression)")
    print("| Model | train / val demos | val L1 | grip acc | best epoch | epochs run | minutes |")
    print("|---|---|---|---|---|---|---|")
    for name, t, split in [("40 tasks (Phase 3)", t3, "regression_long_all"), ("40 + LIBERO-90 (Phase 4)", t4,
                                                                                 "regression_all90")]:
        if t:
            m = t["models"]["regression policy (ours, EMA)"]
            sp = load(PROJECT_ROOT / "outputs" / split / "split.json")
            print(f"| {name} | {len(sp['train'])} / {len(sp['val'])} | {m['l1_norm']:.4f} | {m['grip_acc']:.3f} | "
                  f"{t['best_epoch']} | {t['epochs_run']} | {t['train_minutes']:.0f} |")

    print("\nSuccess rate on the original 40 tasks (10 tasks x 20 starts per suite)")
    print("| Suite | trained on 40 tasks | trained on 40 + LIBERO-90 | difference |")
    print("|---|---|---|---|")
    for s in SUITES:
        a, b = p3[s], p4[s]
        d = f"{100 * (b['success_rate'] - a['success_rate']):+.1f}" if a and b else "–"
        print(f"| {s} | {pct(a and a['success_rate'])} | {pct(b and b['success_rate'])} | {d} |")
    if all(p3[s] for s in SUITES) and all(p4[s] for s in SUITES):
        a, b = (np.mean([r[s]["success_rate"] for s in SUITES]) for r in (p3, p4))
        print(f"| **mean** | **{pct(a)}** | **{pct(b)}** | {100 * (b - a):+.1f} |")

    r = p4["libero_90"]
    if r:
        rates = {int(t): v["success_rate"] for t, v in r["per_task"].items()}
        seen = [v for t, v in rates.items() if t != NO_DEMOS]
        print(f"\nLIBERO-90 (90 tasks x 20 starts = {r['n_episodes']} episodes)")
        print(f"- all 90 tasks: {pct(r['success_rate'])}")
        print(f"- the 89 tasks with demonstrations: {pct(np.mean(seen))}")
        print(f"- task {NO_DEMOS} (no demonstrations, '{r['per_task'][str(NO_DEMOS)]['instruction']}'): "
              f"{pct(rates[NO_DEMOS])}")
        hist = np.histogram(seen, bins=[0, 0.2, 0.5, 0.8, 1.01])[0]
        print(f"- tasks by success rate: <20 %: {hist[0]}, 20-50 %: {hist[1]}, 50-80 %: {hist[2]}, >=80 %: {hist[3]}")
        print("\n| Task | Instruction | Success |\n|---|---|---|")
        for t, v in r["per_task"].items():
            print(f"| {t} | {v['instruction']} | {v['successes']}/{v['n']} |")


if __name__ == "__main__":
    main()
