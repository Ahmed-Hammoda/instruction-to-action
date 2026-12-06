"""Step 15: does the policy really follow the LANGUAGE? Four tests on LIBERO-Goal (all 10 tasks share one kitchen).

    python scripts/09_language_tests.py --ckpt outputs/diffusion_libero_goal/best.pt
    python scripts/09_language_tests.py --ckpt ... --tests para --starts 2      # quick test

Tests (the scene, its objects and the start positions are those of task A; success is judged by LIBERO's goal check):
  swap      start positions of task A, command + success test of task B (every ordered pair A != B,
            --swap-starts starts per pair). We also record whether the robot did task A instead.
  midswap   same pairs, but the robot first gets A's command and after --switch-after steps (it is already
            moving towards A) the command changes to B. Success = B. Tests re-planning from language.
  para      3 held-out rewordings per task (never seen in training), --starts start positions each. Compared
            with the original sentence on the same starts (taken from the normal evaluation, Step 11).
  empty     an empty instruction "" (--starts per task): how much can the robot guess from the scene alone?
            We record which of the 10 goals it reached (any = it did *some* task).

Writes outputs/eval/language_<policy>_<suite>/results.json (every episode, per test summaries).
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)       # no multi-GB core dump if something crashes

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ita.eval.rollout import Episode, LearnedPolicy, run_episodes, save_json  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

# Three rewordings per task, written for this test (the training data only has the original sentence).
# Roughly: 1 = synonym verb, 2 = re-ordered / extra words, 3 = different vocabulary.
PARAPHRASES = {
    0: ["pull open the middle drawer of the cabinet", "open the drawer in the middle of the cabinet",
        "slide out the cabinet's center drawer"],
    1: ["place the bowl on the stove", "move the bowl so it sits on top of the stove",
        "set the bowl down on the cooktop"],
    2: ["place the wine bottle on top of the cabinet", "move the bottle of wine to the top of the cabinet",
        "set the wine bottle up on the cupboard"],
    3: ["open the top drawer and place the bowl inside", "pull out the top drawer, then put the bowl into it",
        "put the bowl in the upper drawer after opening it"],
    4: ["place the bowl on top of the cabinet", "move the bowl up to the top of the cabinet",
        "set the bowl on the cupboard"],
    5: ["slide the plate to the front of the stove", "move the plate so it is in front of the stove",
        "shove the dish toward the front of the cooker"],
    6: ["place the cream cheese in the bowl", "move the cream cheese into the bowl",
        "drop the cream cheese box into the bowl"],
    7: ["switch on the stove", "turn the stove on", "power on the cooktop"],
    8: ["place the bowl on the plate", "move the bowl on top of the plate", "set the bowl down onto the dish"],
    9: ["place the wine bottle on the rack", "move the bottle of wine onto the rack",
        "set the wine bottle in the wine holder"],
}


def clip_nearest(policy: LearnedPolicy, texts: list[str], names: list[str]) -> list[tuple[int, float, float]]:
    """For each text: (closest task by CLIP similarity, similarity to it, similarity to its own task)."""
    T = torch.stack([policy.lang_embedding(n) for n in names])
    out = []
    for t in texts:
        s = T @ policy.lang_embedding(t)
        out.append((int(s.argmax()), float(s.max()), s))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--tests", nargs="*", default=["swap", "midswap", "para", "empty"])
    p.add_argument("--swap-starts", type=int, default=3, help="start positions per (A, B) pair")
    p.add_argument("--switch-after", type=int, default=48, help="midswap: steps (6 chunks) before the change")
    p.add_argument("--starts", type=int, default=10, help="para/empty: start positions per sentence")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--videos", type=int, default=4, help="save videos of N episodes per test (spread over tasks)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    assert args.suite == "libero_goal", "the swap tests need tasks that share one scene (LIBERO-Goal)"

    from ita.data.embed import sim_task_names
    names = sim_task_names(args.suite)
    K = len(names)
    label = Path(args.ckpt).parent.name.replace(f"_{args.suite}", "")
    out = Path(args.out or PROJECT_ROOT / "outputs" / "eval" / f"language_{label}_{args.suite}")
    policy = LearnedPolicy(args.ckpt, load_config()["data"]["cache_dir"], seed=args.seed)
    S = args.suite

    episodes: dict[str, list[Episode]] = {}
    if "swap" in args.tests or "midswap" in args.tests:
        pairs = [(a, b) for b in range(K) for a in range(K) if a != b]
        starts = lambda a: [(3 * a + j) % 50 for j in range(args.swap_starts)]          # noqa: E731
        if "swap" in args.tests:
            episodes["swap"] = [Episode(S, a, i, names[b], goal_task=b, watch=[a])
                                for a, b in pairs for i in starts(a)]
        if "midswap" in args.tests:
            episodes["midswap"] = [Episode(S, a, i, names[a], goal_task=b, watch=[a],
                                           switch=(args.switch_after, names[b]))
                                   for a, b in pairs for i in starts(a)]
    if "para" in args.tests:
        episodes["para"] = [Episode(S, t, i, text, extra={"para": j})
                            for t in range(K) for j, text in enumerate(PARAPHRASES[t]) for i in range(args.starts)]
    if "empty" in args.tests:
        episodes["empty"] = [Episode(S, t, i, "", watch=list(range(K))) for t in range(K) for i in range(args.starts)]

    for test, eps in episodes.items():                      # videos of a few episodes, spread over the list
        for k in range(min(args.videos, len(eps))):
            e = eps[k * len(eps) // args.videos]
            g = e.task_id if e.goal_task is None else e.goal_task
            e.video = str(out / "videos" / f"{test}_scene{e.task_id}_goal{g}_start{e.init_index}")

    res = {"policy": label, "ckpt": args.ckpt, "suite": S, "instructions": names, "settings": vars(args)}
    t0 = time.time()
    for test, eps in episodes.items():
        print(f"\n[{test}] {len(eps)} episodes", flush=True)
        t1 = time.time()
        done = run_episodes(policy, eps, n_workers=args.workers, log=lambda m: print(m, flush=True))
        rows = [{"scene_task": e.task_id, "init": e.init_index, "instruction": e.instruction,
                 "goal_task": e.task_id if e.goal_task is None else e.goal_task, "success": e.success,
                 "steps": e.steps, "watch_hit": e.extra.get("watch_hit"), "para": e.extra.get("para")}
                for e in done]
        r = {"n": len(rows), "success_rate": float(np.mean([x["success"] for x in rows])),
             "minutes": (time.time() - t1) / 60, "episodes": rows}
        if test in ("swap", "midswap"):
            r["per_scene_task"] = {a: float(np.mean([x["success"] for x in rows if x["scene_task"] == a]))
                                   for a in range(K)}
            # did the robot do the scene's own task A (the start positions' original task) instead of B?
            r["did_A_instead"] = float(np.mean([bool(x["watch_hit"]) and not x["success"] for x in rows]))
            r["per_goal"] = {b: float(np.mean([x["success"] for x in rows if x["goal_task"] == b])) for b in range(K)}
            r["instant_success"] = int(sum(x["success"] and x["steps"] <= 8 for x in rows))   # goal true at start?
        if test == "para":
            r["per_level"] = {j: float(np.mean([x["success"] for x in rows if x["para"] == j])) for j in range(3)}
            r["per_sentence"] = []
            for t in range(K):
                for j, text in enumerate(PARAPHRASES[t]):
                    xs = [x["success"] for x in rows if x["goal_task"] == t and x["para"] == j]
                    near, sim, sims = clip_nearest(policy, [text], names)[0]
                    r["per_sentence"].append({"task": t, "level": j, "text": text, "success": int(sum(xs)),
                                              "n": len(xs), "clip_nearest_task": near,
                                              "clip_sim_own": float(sims[t]), "clip_sim_nearest": sim})
            # the original sentence on the same start positions (from the Step 11 evaluation, if present)
            ref = PROJECT_ROOT / "outputs" / "eval" / f"{label}_{S}" / "results.json"
            if ref.exists():
                orig = [e for e in json.loads(ref.read_text())["episodes"] if e["init"] < args.starts]
                r["original_same_starts"] = float(np.mean([e["success"] for e in orig]))
                r["original_per_task"] = {t: int(sum(e["success"] for e in orig if e["task_id"] == t))
                                          for t in range(K)}
        if test == "empty":
            r["did_some_task"] = float(np.mean([bool(x["watch_hit"]) for x in rows]))
            counts = np.zeros(K, int)
            for x in rows:
                for t in x["watch_hit"] or []:
                    counts[t] += 1
            r["goals_reached_count"] = counts.tolist()
        res[test] = r
        save_json(out / "results.json", res)
        line = f"[result] {label} {test}: success {r['success_rate']:.1%} over {r['n']} episodes"
        if "did_A_instead" in r:
            line += f" | did the start task A instead {r['did_A_instead']:.1%}"
        if "per_level" in r:
            line += " | per rewording level " + " / ".join(f"{v:.0%}" for v in r["per_level"].values())
            if "original_same_starts" in r:
                line += f" | original sentence {r['original_same_starts']:.1%}"
        if "did_some_task" in r:
            line += f" | reached some task's goal {r['did_some_task']:.1%}"
        print(line, flush=True)
    res["minutes"] = (time.time() - t0) / 60
    save_json(out / "results.json", res)
    print(f"[saved] {out / 'results.json'}")


if __name__ == "__main__":
    main()
