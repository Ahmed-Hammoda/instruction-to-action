"""Markdown tables of Phase 3 (all 40 instructions): success per suite and per task for the three action heads,
and the multi-task (40 tasks) vs single-suite (LIBERO-Goal only) comparison on the same Goal starts.

    python scripts/12_phase3_report.py          # prints the tables (pasted into EXPERIMENTS.md)
"""

import json

import numpy as np

from ita.utils import PROJECT_ROOT

HEADS = ["regression", "diffusion", "flow", "regression_long", "flow_long"]   # *_long: fairness re-runs (P3-L/P3-R)
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
EVAL = PROJECT_ROOT / "outputs" / "eval"


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(x):
    return "–" if x is None else f"{100 * x:.1f} %"


def main():
    res = {h: {s: load(EVAL / f"{h}_all_{s}" / "results.json") for s in SUITES} for h in HEADS}
    train = {h: load(PROJECT_ROOT / "outputs" / f"{h}_all" / "results.json") for h in HEADS}

    print("Training (all 40 tasks, 1525 train / 168 val demos)")
    print("| Head | val L1 (sampled) | grip acc | best epoch | epochs run | minutes |")
    print("|---|---|---|---|---|---|")
    for h in HEADS:
        t = train[h]
        if t:
            m = t["models"][f"{t['policy']} policy (ours, EMA)"]
            print(f"| {h} | {m['l1_norm']:.4f} | {m['grip_acc']:.3f} | {t['best_epoch']} | {t['epochs_run']} | "
                  f"{t['train_minutes']:.0f} |")

    print("\nSimulator success rate per suite (10 tasks x N starts)")
    print("| Suite | " + " | ".join(HEADS) + " |")
    print("|---|" + "---|" * len(HEADS))
    for s in SUITES:
        print(f"| {s} | " + " | ".join(pct(res[h][s]["success_rate"]) if res[h][s] else "–" for h in HEADS) + " |")
    means = {h: [res[h][s]["success_rate"] for s in SUITES if res[h][s]] for h in HEADS}
    print("| **mean of the 4 suites** | " + " | ".join(
        f"**{pct(np.mean(means[h]))}**" + ("" if len(means[h]) == 4 else f" ({len(means[h])}/4)") if means[h] else "–"
        for h in HEADS) + " |")
    n_eps = {h: sum(res[h][s]["n_episodes"] for s in SUITES if res[h][s]) for h in HEADS}
    print("| episodes | " + " | ".join(str(n_eps[h]) for h in HEADS) + " |")

    print("\nPer task (successes / N)")
    print("| Suite | Task | Instruction | " + " | ".join(HEADS) + " |")
    print("|---|---|---|" + "---|" * len(HEADS))
    for s in SUITES:
        ref = next((res[h][s] for h in HEADS if res[h][s]), None)
        if not ref:
            continue
        for t, r in ref["per_task"].items():
            cells = []
            for h in HEADS:
                x = res[h][s]["per_task"][t] if res[h][s] else None
                cells.append(f"{x['successes']}/{x['n']}" if x else "–")
            print(f"| {s.replace('libero_', '')} | {t} | {r['instruction']} | " + " | ".join(cells) + " |")

    print("\nLIBERO-Goal: model trained on all 40 tasks vs model trained on LIBERO-Goal only (same starts)")
    print("| Head | Goal-only model | 40-task model | difference |")
    print("|---|---|---|---|")
    for h in HEADS:
        multi, single = res[h]["libero_goal"], load(EVAL / f"{h.replace('_long', '')}_libero_goal" / "results.json")
        if not (multi and single):
            continue
        n = max(e["init"] for e in multi["episodes"]) + 1
        a = np.mean([e["success"] for e in single["episodes"] if e["init"] < n])
        b = multi["success_rate"]
        print(f"| {h} | {pct(a)} | {pct(b)} | {100 * (b - a):+.1f} points |")


if __name__ == "__main__":
    main()
