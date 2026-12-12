"""Phase 5, Step 24: text-only test of the auto-correct front-end (InstructionMatcher). No simulator, ~1 minute.

    python scripts/16_matcher_test.py

For every test sentence the matcher must return the original instruction it means; unknown commands must be
refused. Test sets (none of them is in the training bank):
    hard        40 hand-written rewordings, one per original task       (HARD_PARAPHRASES)
    phase2      30 rewordings of LIBERO-Goal from Step 15              (scripts/09_language_tests.py)
    typo        the 40 original sentences with 2 random spelling mistakes, 3 versions each (seed 123)
    hard+typo   the hard rewordings with 1 spelling mistake
    unknown     14 commands that are no training task                  (UNKNOWN_COMMANDS)
Candidates: the 40 original instructions (as in the demo's "all 40 tasks" model) and all 111 (the Phase 4 model).
Equivalent sentences of different scenes ("place it in" / "put it in") count as the same instruction.
Prints accuracy and refusal rate for a range of thresholds, and writes outputs/eval/matcher_test.json.
"""

import json
import re

import numpy as np

from ita.data.embed import sim_task_names
from ita.data.language import HARD_PARAPHRASES, UNKNOWN_COMMANDS, InstructionMatcher, add_typos, vocabulary
from ita.utils import PROJECT_ROOT, load_config


def same(a: str, b: str) -> bool:
    n = lambda s: re.sub(r"\bplace\b", "put", s.replace("cream cheese box", "cream cheese")   # noqa: E731
                         .replace("wine rack", "rack"))
    return n(a) == n(b)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexical", type=float, default=0.3, help="weight of the word-overlap term")
    args = ap.parse_args()
    cfg = load_config()
    m = InstructionMatcher(cfg["data"]["cache_dir"], lexical=args.lexical)
    orig = [str(t) for t in m.texts[:, 0]]
    vocab = vocabulary(orig)
    rng = np.random.default_rng(123)
    src = (PROJECT_ROOT / "scripts" / "09_language_tests.py").read_text()
    ns: dict = {}
    exec(src[src.index("PARAPHRASES = {"): src.index("}\n", src.index("PARAPHRASES = {")) + 2], ns)
    goal = sim_task_names("libero_goal")
    tests = {
        "hard": [(p, o) for o, p in HARD_PARAPHRASES.items()],
        "phase2": [(p, goal[t]) for t, ps in ns["PARAPHRASES"].items() for p in ps],
        "typo": [(add_typos(o, rng, 2, vocab), o) for o in orig[:40] for _ in range(3)],
        "hard+typo": [(add_typos(p, rng, 1, vocab), o) for o, p in HARD_PARAPHRASES.items()],
        "unknown": [(u, None) for u in UNKNOWN_COMMANDS],
    }
    bank = {str(t) for row in m.texts for t in row}
    leak = sum(s in bank for v in tests.values() for s, _ in v)
    print(f"[check] test sentences that are in the training bank: {leak} (should be 0)")

    rows, report = [], {}
    for cand_name, allowed in (("40 instructions", list(range(40))), ("111 instructions", None)):
        res = {name: [(s, exp, m.match(s, allowed)) for s, exp in v] for name, v in tests.items()}
        print(f"\n=== candidates: {cand_name} ===")
        print(f"{'threshold':>9} " + " ".join(f"{n:>10}" for n in tests) + "   (known: correct AND accepted; unknown: refused)")
        best = None
        for th in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            acc = {}
            for name, r in res.items():
                if name == "unknown":
                    acc[name] = np.mean([x["score"] < th for _, _, x in r])
                else:
                    acc[name] = np.mean([same(x["instruction"], e) and x["score"] >= th for _, e, x in r])
            print(f"{th:>9.2f} " + " ".join(f"{acc[n]:>10.0%}" for n in tests))
            score = np.mean([acc[n] for n in tests])
            if best is None or score > best[0]:
                best = (score, th, acc)
        top1 = {n: float(np.mean([same(x["instruction"], e) for _, e, x in r])) for n, r in res.items() if n != "unknown"}
        print("  right instruction ignoring the threshold: " + ", ".join(f"{n} {v:.0%}" for n, v in top1.items()))
        print(f"  best threshold {best[1]:.2f} (mean over the 5 sets {best[0]:.0%})")
        wrong = [(s, e, x) for n, r in res.items() if n != "unknown" for s, e, x in r if not same(x["instruction"], e)]
        for s, e, x in wrong[:12]:
            print(f"  WRONG  '{s}'  ->  '{x['instruction']}' ({x['score']:.2f})   expected '{e}'")
        report[cand_name] = {"best_threshold": best[1], "at_best": {k: float(v) for k, v in best[2].items()},
                             "top1": top1,
                             "examples": [{"set": n, "text": s, "expected": e, "matched": x["instruction"],
                                           "corrected": x["corrected"], "score": x["score"]}
                                          for n, r in res.items() for s, e, x in r]}
    out = PROJECT_ROOT / "outputs" / "eval" / "matcher_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
