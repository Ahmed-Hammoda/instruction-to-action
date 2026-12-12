"""Phase 5, Step 26: success in the simulator when the instruction is reworded or misspelled.

    python scripts/17_robustness_sim.py --ckpt outputs/regression_lang_all90/best.pt
    python scripts/17_robustness_sim.py --ckpt outputs/regression_long_all/best.pt           # the old best model
    python scripts/17_robustness_sim.py --ckpt ... --matcher     # through the auto-correct front-end first
    python scripts/17_robustness_sim.py --ckpt ... --tests typo --starts 2 --tasks-per-suite 2   # quick test

Tests (scene, start positions and success check of the original task; only the sentence changes). None of the
sentences is in the training bank (ita/data/language.py checks it):
  hard      the 40 original tasks, one hand-written rewording each (HARD_PARAPHRASES), --starts starts
  typo      the 40 original sentences with 2 spelling mistakes, a different random version per start (seed 7)
  goalpara  the 30 Phase 2 rewordings of LIBERO-Goal (scripts/09_language_tests.py), --starts starts
--matcher: the sentence first goes through InstructionMatcher (candidates: the 40 original instructions); the robot
gets the matched original sentence; a refused sentence counts as a failure (nothing executed).
Compared with the same model, same starts, original sentence (outputs/eval/<label>_<suite>/results.json).
Writes outputs/eval/robust_<label>[_matcher]/results.json (and progress.jsonl: every finished episode, saved at
once, so an interrupted run continues where it stopped when started again).
"""

import argparse
import ctypes
import os
import time
from pathlib import Path

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)       # no multi-GB core dump if something crashes

import json  # noqa: E402

import numpy as np  # noqa: E402

from ita.data.embed import sim_task_names  # noqa: E402
from ita.data.language import HARD_PARAPHRASES, add_typos, vocabulary  # noqa: E402
from ita.eval.rollout import Episode, LearnedPolicy, run_episodes, save_json  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def phase2_paraphrases() -> dict[int, list[str]]:
    src = (PROJECT_ROOT / "scripts" / "09_language_tests.py").read_text()
    start = src.index("PARAPHRASES = {")
    ns: dict = {}
    exec(src[start: src.index("}\n", start) + 2], ns)
    return ns["PARAPHRASES"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tests", nargs="*", default=["hard", "typo", "goalpara"])
    p.add_argument("--starts", type=int, default=10, help="start positions per sentence (0 .. starts-1)")
    p.add_argument("--tasks-per-suite", type=int, default=10)
    p.add_argument("--matcher", action="store_true", help="auto-correct the sentence first (InstructionMatcher)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--videos", type=int, default=1, help="videos of the first N starts per task and test")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config()
    label = Path(args.ckpt).parent.name + ("_matcher" if args.matcher else "")
    out = Path(args.out or PROJECT_ROOT / "outputs" / "eval" / f"robust_{label}")
    names = {s: sim_task_names(s) for s in SUITES}
    vocab = vocabulary([n for s in SUITES for n in names[s]])
    starts = range(args.starts)

    # (test, suite, task, start, sentence)
    plan = []
    for s in SUITES:
        for t, n in enumerate(names[s][: args.tasks_per_suite]):
            for i in starts:
                if "hard" in args.tests:
                    plan.append(("hard", s, t, i, HARD_PARAPHRASES[n]))
                if "typo" in args.tests:
                    plan.append(("typo", s, t, i, add_typos(n, np.random.default_rng(7 + 1000 * t + i), 2, vocab)))
    if "goalpara" in args.tests:
        for t, ps in phase2_paraphrases().items():
            if t < args.tasks_per_suite:
                plan += [("goalpara", "libero_goal", t, i, ps_j) for ps_j in ps for i in starts]

    matched = {}
    if args.matcher:
        from ita.data.language import InstructionMatcher
        m = InstructionMatcher(cfg["data"]["cache_dir"])
        for sent in {x[4] for x in plan}:
            matched[sent] = m.match(sent, list(range(40)))

    policy = LearnedPolicy(args.ckpt, cfg["data"]["cache_dir"], execute_steps=cfg["eval"]["execute_steps"])
    episodes, refused = [], []
    seen_video: set = set()
    for test, s, t, i, sent in plan:
        told = sent
        if args.matcher:
            r = matched[sent]
            if not r["known"]:
                refused.append({"test": test, "suite": s, "task": t, "init": i, "sentence": sent, "score": r["score"]})
                continue
            told = r["instruction"]
        key = (test, s, t)
        video = None
        if i < args.videos and key not in seen_video:
            seen_video.add(key)
            video = str(out / "videos" / f"{test}_{s}_task{t}_init{i}")
        e = Episode(s, t, i, told, video=video)
        e.extra.update(test=test, sentence=sent)
        episodes.append(e)
    print(f"[robust] {label}: {len(plan)} episodes planned ({', '.join(args.tests)}), "
          f"{len(refused)} refused by the matcher, {len(episodes)} to simulate", flush=True)

    t0 = time.time()
    by_suite: dict[str, list[Episode]] = {}
    for e in episodes:
        by_suite.setdefault(e.suite, []).append(e)
    done = []
    for s, eps in by_suite.items():                   # one run per suite: the step limit depends on the suite
        print(f"[robust] {s}: {len(eps)} episodes", flush=True)
        done += run_episodes(policy, eps, args.workers, flip=cfg["eval"]["flip_sim_images"],
                             log=lambda x: print(x, flush=True), progress=out / "progress.jsonl",
                             tag=f"{Path(args.ckpt).resolve()}@{os.path.getmtime(args.ckpt):.0f}|{args.matcher}")

    # the same model with the original sentences, same starts (from its normal evaluation, if it exists)
    base_label = Path(args.ckpt).parent.name
    orig = {}
    for s in SUITES:
        f = PROJECT_ROOT / "outputs" / "eval" / f"{base_label}_{s}" / "results.json"
        if f.exists():
            for e in json.loads(f.read_text())["episodes"]:
                orig[(s, e["task_id"], e["init"])] = e["success"]

    summary = {}
    for test in args.tests:
        eps = [e for e in done if e.extra["test"] == test]
        n_ref = sum(r["test"] == test for r in refused)
        n = len(eps) + n_ref
        if not n:
            continue
        row = {"n": n, "success": float(sum(e.success for e in eps) / n), "refused": n_ref / n, "per_suite": {}}
        same = [orig[(e.suite, e.task_id, e.init_index)] for e in eps if (e.suite, e.task_id, e.init_index) in orig]
        same += [orig[(r["suite"], r["task"], r["init"])] for r in refused if r["test"] == test
                 and (r["suite"], r["task"], r["init"]) in orig]
        if len(same) == n:
            row["original_same_starts"] = float(np.mean(same))
        for s in SUITES:
            es = [e for e in eps if e.suite == s]
            nr = sum(r["test"] == test and r["suite"] == s for r in refused)
            if es or nr:
                row["per_suite"][s] = float(sum(e.success for e in es) / (len(es) + nr))
        summary[test] = row
        o = f" | original sentence, same starts {row['original_same_starts']:.1%}" if "original_same_starts" in row else ""
        print(f"[result] {test:9s} success {row['success']:.1%} over {n} episodes"
              + (f" ({row['refused']:.0%} refused)" if args.matcher else "") + o + " | "
              + " ".join(f"{k.replace('libero_', '')} {v:.0%}" for k, v in row["per_suite"].items()), flush=True)

    save_json(out / "results.json", {
        "ckpt": args.ckpt, "matcher": args.matcher, "tests": args.tests, "starts": args.starts,
        "minutes": (time.time() - t0) / 60, "summary": summary, "refused": refused,
        "episodes": [{"test": e.extra["test"], "suite": e.suite, "task_id": e.task_id, "init": e.init_index,
                      "sentence": e.extra["sentence"], "told": e.instruction, "success": e.success, "steps": e.steps}
                     for e in done]})
    print(f"[saved] {out / 'results.json'}", flush=True)
    os._exit(0)                                       # skip EGL teardown


if __name__ == "__main__":
    main()
