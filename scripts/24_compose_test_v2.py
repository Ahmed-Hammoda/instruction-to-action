"""Step 34d · composition test v2: the held-out NEW object -> place combinations in 9 environments
(outputs/compose/plan.json "test", chosen by scripts/23_compose_plan.py: never generated, never trained, their
sentences never in the language bank). Each combination runs in its scene from the fixed LIBERO start positions of
that scene's task (0-19 = report, 20-39 = decisions), with the success test written as a BDDL predicate.

    python scripts/24_compose_test_v2.py --ckpt outputs/regression_lang_all90/best.pt            # final model
    python scripts/24_compose_test_v2.py --ckpt outputs/xyz/best.pt --skills --first-init 20

Results: outputs/eval/compose2_<model>[_skills][_init20]/results.json
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from ita.data.skills import plan  # noqa: E402
from ita.eval.rollout import Episode, LearnedPolicy, run_episodes, save_json  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402


def check_start_states(tests, inits) -> dict:
    """(scene, text) -> start indices where the goal is NOT already true (an episode that starts solved is skipped)."""
    from ita.eval.sim import LiberoSim
    sim, ok = LiberoSim(), {}
    for c in tests:
        sim.load(c["suite"], c["task"])
        good = []
        for i in inits:
            sim.reset(i)
            sim.set_custom_goal([[c["pred"], c["object"], c["target"]]])
            if not sim.success():
                good.append(i)
        ok[(c["scene"], c["text"])] = good
    sim.close()
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(PROJECT_ROOT / "outputs" / "regression_lang_all90" / "best.pt"))
    p.add_argument("--plan", default=str(PROJECT_ROOT / "outputs" / "compose" / "plan.json"))
    p.add_argument("--starts", type=int, default=20)
    p.add_argument("--first-init", type=int, default=0, help="0 = report (0-19); 20 = decisions (20-39)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--videos", type=int, default=1)
    p.add_argument("--skills", action="store_true", help="run each command as 'pick up X' then 'place it Y'")
    p.add_argument("--out", default=None)
    p.add_argument("--name-object", action="store_true", help="V11: include the picked object in the placement skill")
    p.add_argument("--guide", action="store_true", help="Step 36: camera-located position guidance (fix WHERE): the "
                   "arm is brought above the instructed object / place, the learned policy grasps / places")
    args = p.parse_args()
    if args.name_object and not args.skills:
        p.error("--name-object requires --skills")

    cfg = load_config()
    tests = json.load(open(args.plan))["test"]
    label = (Path(args.ckpt).parent.name + ("_skills" if args.skills else "")
             + (f"_init{args.first_init}" if args.first_init else ""))
    if args.name_object:
        label += "_named"
    out = Path(args.out or PROJECT_ROOT / "outputs" / "eval" / f"compose2_{label}")
    inits = list(range(args.first_init, args.first_init + args.starts))
    valid = check_start_states(tests, inits)

    episodes = []
    for c in tests:
        for i in valid[(c["scene"], c["text"])]:
            video = str(out / "videos" / f"{c['scene']}_{c['text'].replace(' ', '_')}_init{i}") \
                if i < args.first_init + args.videos else None
            e = Episode(c["suite"], c["task"], i, c["text"], video=video)
            e.extra.update(test="compose2", scene=c["scene"], sentence=c["text"],
                           goal_state=[[c["pred"], c["object"], c["target"]]])
            if args.skills and plan(c["text"]):
                e.extra["plan"] = plan(c["text"])
                if args.name_object:
                    from ita.data.skills import parse
                    e.extra["plan"][1::2] = [f"place {obj} {where}" for obj, where in parse(c["text"])]
            if args.guide:                    # Step 36: camera position guidance (WHERE) around the same policy
                assert e.extra.get("plan"), "--guide needs --skills"
                # caddy compartments: the camera finds them (centre + offset, 0.3-2.2 cm), but guided low releases
                # land on the narrow walls (decision starts: 50 % -> 0 %), so the policy places into compartments itself
                e.extra["guide"] = {"obj": c["object"], "place": None if "caddy" in c["target"] else c["target"]}
            episodes.append(e)
    print(f"[compose2] {len(tests)} held-out combinations, {len(episodes)} episodes "
          f"(skipped {len(tests) * len(inits) - len(episodes)} that start solved)", flush=True)

    policy = LearnedPolicy(args.ckpt, cfg["data"]["cache_dir"], execute_steps=cfg["eval"]["execute_steps"])
    t0 = time.time()
    done = run_episodes(policy, episodes, args.workers, flip=cfg["eval"]["flip_sim_images"],
                        log=lambda x: print(x, flush=True), progress=out / "progress.jsonl",
                        tag=f"{Path(args.ckpt).resolve()}@{os.path.getmtime(args.ckpt):.0f}|compose2")
    per = defaultdict(lambda: [0, 0, 0, 0])
    for e in done:
        k = (e.extra["scene"], e.extra["sentence"])
        per[k][0] += e.success
        per[k][1] += 1
        per[k][2] += bool(e.extra.get("switches"))
        per[k][3] += (e.extra.get("obj_lift") or 0) > 0.03        # the OBJECT really rose 3 cm (not just the hand)
    rows = [{"scene": k[0], "sentence": k[1], "success": s, "n": n, "hand_closed_lifted": sw, "object_lifted": ol}
            for k, (s, n, sw, ol) in per.items()]
    total_s, total_n = sum(r["success"] for r in rows), sum(r["n"] for r in rows)
    print(f"\n=== Composition test v2: {Path(args.ckpt).parent.name}{' (2 skills)' if args.skills else ''}, "
          f"start positions {inits[0]}-{inits[-1]} ===")
    print("| Environment | New command | Success | Object really lifted |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['scene']} | {r['sentence']} | {r['success']}/{r['n']} ({r['success'] / r['n']:.0%}) | "
              f"{r['object_lifted']}/{r['n']} |")
    total_l = sum(r["object_lifted"] for r in rows)
    print(f"| **All** | | **{total_s}/{total_n} ({total_s / total_n:.1%})** | {total_l}/{total_n} |")
    save_json(out / "results.json", {"ckpt": args.ckpt, "skills": args.skills, "first_init": args.first_init,
                                     "name_object": args.name_object, "guide": args.guide,
                                     "success_rate": total_s / total_n, "rows": rows,
                                     "minutes": (time.time() - t0) / 60})
    print(f"[compose2] saved {out / 'results.json'} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
