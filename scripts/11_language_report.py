"""Markdown tables of the Step 15 language tests for the three action heads (pasted into EXPERIMENTS.md).

    python scripts/11_language_report.py            # prints the tables
"""

import json

import numpy as np

from ita.utils import PROJECT_ROOT

HEADS = ["regression", "diffusion", "flow"]


def load(head):
    p = PROJECT_ROOT / "outputs" / "eval" / f"language_{head}_libero_goal" / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return f"{100 * x:.1f} %"


def main():
    res = {h: load(h) for h in HEADS}
    res = {h: r for h, r in res.items() if r}
    hs = list(res)
    normal = {h: json.loads((PROJECT_ROOT / "outputs" / "eval" / f"{h}_libero_goal" / "results.json").read_text())
              for h in hs}

    print("| Test | " + " | ".join(hs) + " |")
    print("|---|" + "---|" * len(hs))
    print("| Normal evaluation (500 ep., Step 11/13) | " + " | ".join(pct(normal[h]["success_rate"]) for h in hs) + " |")
    rows = [("swap", "Swap at start: command B from task A's start (270 ep.)", "success_rate"),
            ("swap", "… robot did task A instead", "did_A_instead"),
            ("midswap", "Swap mid-episode: A for 48 steps, then B (270 ep.)", "success_rate"),
            ("midswap", "… robot did task A instead", "did_A_instead"),
            ("para", "Original sentence, same 100 starts", "original_same_starts"),
            ("para", "Held-out rewordings (300 ep.)", "success_rate"),
            ("empty", "Empty instruction: the scene's own task (100 ep.)", "success_rate"),
            ("empty", "… reached SOME task's goal", "did_some_task")]
    for test, name, key in rows:
        print(f"| {name} | " + " | ".join(pct(res[h][test][key]) if test in res[h] else "–" for h in hs) + " |")
    for j, lv in enumerate(["synonym verb", "re-ordered / extra words", "different vocabulary"]):
        print(f"| Rewording level {j + 1} ({lv}, 100 ep.) | " +
              " | ".join(pct(res[h]["para"]["per_level"][str(j)]) for h in hs) + " |")

    # rewordings: CLIP nearest task vs success
    r0 = res[hs[0]]["para"]["per_sentence"]
    print("\nRewordings (successes / 10 per head); CLIP = cosine similarity to its own task's sentence, "
          "nearest = the training sentence CLIP finds closest")
    print("| Task | Level | Rewording | CLIP own | CLIP nearest task | " + " | ".join(hs) + " |")
    print("|---|---|---|---|---|" + "---|" * len(hs))
    for i, x in enumerate(r0):
        near = x["clip_nearest_task"]
        mark = "" if near == x["task"] else " ⚠"
        print(f"| {x['task']} | {x['level'] + 1} | {x['text']} | {x['clip_sim_own']:.3f} | {near}{mark} | " +
              " | ".join(str(res[h]["para"]["per_sentence"][i]["success"]) for h in hs) + " |")
    for h in hs:
        ps = res[h]["para"]["per_sentence"]
        own = [x["success"] / x["n"] for x in ps if x["clip_nearest_task"] == x["task"]]
        other = [x["success"] / x["n"] for x in ps if x["clip_nearest_task"] != x["task"]]
        print(f"{h}: rewordings closest (CLIP) to their own task {np.mean(own):.1%} ({len(own)} sentences), "
              f"closest to another task {np.mean(other) if other else float('nan'):.1%} ({len(other)} sentences)")

    print("\nPer goal task B, success of swap / midswap")
    print("| Goal B | " + " | ".join(f"{h} swap | {h} mid" for h in hs) + " |")
    print("|---|" + "---|---|" * len(hs))
    for b in range(10):
        print(f"| {b} | " + " | ".join(f"{pct(res[h]['swap']['per_goal'][str(b)])} | "
                                       f"{pct(res[h]['midswap']['per_goal'][str(b)])}" for h in hs) + " |")

    print("\nEmpty instruction: how often each task's goal was reached (out of 100 episodes)")
    print("| Head | " + " | ".join(str(t) for t in range(10)) + " |")
    print("|---|" + "---|" * 10)
    for h in hs:
        print(f"| {h} | " + " | ".join(str(c) for c in res[h]["empty"]["goals_reached_count"]) + " |")


if __name__ == "__main__":
    main()
