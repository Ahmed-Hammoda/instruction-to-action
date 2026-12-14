"""Step 28 · composition test: can the model do NEW combinations of objects and places it already knows?

All commands are in the main kitchen (LIBERO-Goal scene). Every object and every place appears in training, but
never in this combination, so no LIBERO task has these goals: the success tests are written here as BDDL predicates
(LiberoSim.set_custom_goal). The model gets the sentence exactly as typed (no auto-correct, which would map it to a
known task). Each command uses the scene + start positions of a trained task with the same object (`base`).

Also recorded: which of the 10 TRAINED main-kitchen goals were reached during the episode ("did an old task instead").

    python scripts/19_compose_test.py                                  # final model, start positions 0-19
    python scripts/19_compose_test.py --ckpt outputs/xyz/best.pt --first-init 20
    python scripts/19_compose_test.py --ckpt outputs/regression_skills_all90/best.pt --skills   # Step 31

--skills (Step 31): a pick-and-place command is run as its skills, "pick up the cream cheese" then "place it on the
plate"; the robot switches once the object is grasped and lifted 3 cm (ita/eval/rollout.py: advance_plan). The drawer
commands are not pick-and-place and keep the whole sentence. Three TRAINED kitchen tasks are also run as skills
(controls: does running a known task as two skills still work?), reported separately.

Results: outputs/eval/compose_<model>[_skills][_init20]/results.json (+ a few videos)
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from ita.data.embed import sim_task_names  # noqa: E402
from ita.data.skills import plan  # noqa: E402
from ita.eval.rollout import Episode, LearnedPolicy, run_episodes, save_json  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

SUITE = "libero_goal"
# (command, goal predicates, base task: its scene + start positions; what was seen in training)
COMPOSE = [
    ("put the wine bottle on the stove", [["on", "wine_bottle_1", "flat_stove_1_cook_region"]], 2,
     "wine bottle -> cabinet top / rack; stove <- bowl"),
    ("put the cream cheese on the plate", [["on", "cream_cheese_1", "plate_1"]], 6,
     "cream cheese -> bowl; plate <- bowl"),
    ("put the cream cheese on the stove", [["on", "cream_cheese_1", "flat_stove_1_cook_region"]], 6,
     "cream cheese -> bowl; stove <- bowl"),
    ("put the cream cheese on top of the cabinet", [["on", "cream_cheese_1", "wooden_cabinet_1_top_side"]], 6,
     "cream cheese -> bowl; cabinet top <- bowl, wine bottle"),
    ("put the wine bottle on the plate", [["on", "wine_bottle_1", "plate_1"]], 9,
     "wine bottle -> rack / cabinet top; plate <- bowl"),
    ("open the top drawer of the cabinet", [["open", "wooden_cabinet_1_top_region"]], 3,
     "only inside 'open the top drawer and put the bowl inside'"),
    ("open the bottom drawer of the cabinet", [["open", "wooden_cabinet_1_bottom_region"]], 0,
     "middle drawer here; 'bottom drawer' only in another kitchen (LIBERO-90)"),
]
# --skills only: trained main-kitchen tasks, run as skills with their own goals
CONTROLS = ["put the bowl on the stove", "put the wine bottle on the rack", "put the cream cheese in the bowl"]


def _check_goals_worker(conn) -> None:
    from ita.eval.sim import LiberoSim
    try:
        sim = LiberoSim()
        for cmd, goal, base, _ in COMPOSE:
            sim.load(SUITE, base)
            sim.set_custom_goal(goal)
            sim.reset(0)
            if sim.success():
                raise AssertionError(f"'{cmd}' is already done at the start")
        conn.send("ok")
    except Exception as e:                            # noqa: BLE001
        conn.send(f"{type(e).__name__}: {e}")
    os._exit(0)                                       # no EGL teardown (it can segfault)


def check_goals() -> None:
    """Every custom goal must exist in the scene and be FALSE at the start (otherwise the test is meaningless).
    Runs in its own process: a simulator opened and closed in the main process can crash it (EGL)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    proc = ctx.Process(target=_check_goals_worker, args=(b,))
    proc.start()
    msg = a.recv()
    proc.join(timeout=10)
    assert msg == "ok", msg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(PROJECT_ROOT / "outputs" / "regression_lang_all90" / "best.pt"))
    p.add_argument("--starts", type=int, default=20, help="start positions per command")
    p.add_argument("--first-init", type=int, default=0, help="0 = report (0-19); 20 = decisions (20-39)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--videos", type=int, default=2, help="videos for the first n start positions of each command")
    p.add_argument("--skills", action="store_true", help="run pick-and-place commands as 2 skills (Step 31)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config()
    label = (Path(args.ckpt).parent.name + ("_skills" if args.skills else "")
             + (f"_init{args.first_init}" if args.first_init else ""))
    out = Path(args.out or PROJECT_ROOT / "outputs" / "eval" / f"compose_{label}")
    names = sim_task_names(SUITE)

    print("[compose] checking that every new goal is valid and not already done at the start ...", flush=True)
    check_goals()

    episodes = []
    for cmd, goal, base, _ in COMPOSE:
        for i in range(args.first_init, args.first_init + args.starts):
            video = str(out / "videos" / f"{cmd.replace(' ', '_')}_init{i}") \
                if i < args.first_init + args.videos else None
            e = Episode(SUITE, base, i, cmd, video=video, watch=list(range(len(names))))
            e.extra.update(test="compose", sentence=cmd, goal_state=goal)
            if args.skills and plan(cmd):
                e.extra["plan"] = plan(cmd)
            episodes.append(e)
    if args.skills:
        for cmd in CONTROLS:
            t = [n.lower() for n in names].index(cmd)
            for i in range(args.first_init, args.first_init + args.starts):
                e = Episode(SUITE, t, i, cmd, watch=list(range(len(names))))
                e.extra.update(test="compose-control", sentence=cmd, plan=plan(cmd))
                episodes.append(e)
    print(f"[compose] {len(COMPOSE)} new commands x {args.starts} start positions = {len(episodes)} episodes",
          flush=True)

    policy = LearnedPolicy(args.ckpt, cfg["data"]["cache_dir"], execute_steps=cfg["eval"]["execute_steps"])
    t0 = time.time()
    done = run_episodes(policy, episodes, args.workers, flip=cfg["eval"]["flip_sim_images"],
                        log=lambda x: print(x, flush=True), progress=out / "progress.jsonl",
                        tag=f"{Path(args.ckpt).resolve()}@{os.path.getmtime(args.ckpt):.0f}|compose")

    def switched(eps):   # skills mode: how often the robot grasped + lifted something and moved on to "place it"
        return sum(1 for e in eps if e.extra.get("switches"))

    rows, total_ok, total_old = [], 0, 0
    for cmd, goal, base, seen in COMPOSE:
        eps = [e for e in done if e.instruction == cmd and e.extra.get("test") == "compose"]
        ok = sum(e.success for e in eps)
        old = Counter(names[t] for e in eps if not e.success for t in e.extra.get("watch_hit") or [])
        n_old = sum(1 for e in eps if not e.success and e.extra.get("watch_hit"))
        total_ok, total_old = total_ok + ok, total_old + n_old
        rows.append({"command": cmd, "goal": goal, "base_task": names[base], "seen_in_training": seen,
                     "success": ok, "episodes": len(eps), "rate": ok / max(len(eps), 1),
                     "failed_but_did_a_trained_task": n_old, "trained_tasks_done_instead": dict(old.most_common()),
                     "as_skills": bool(args.skills and plan(cmd)), "reached_place_skill": switched(eps)})
    controls = []
    for cmd in CONTROLS if args.skills else []:
        eps = [e for e in done if e.instruction == cmd and e.extra.get("test") == "compose-control"]
        controls.append({"command": cmd, "plan": plan(cmd), "success": sum(e.success for e in eps),
                         "episodes": len(eps), "reached_place_skill": switched(eps)})
    n = sum(r["episodes"] for r in rows)
    summary = {"ckpt": args.ckpt, "first_init": args.first_init, "starts": args.starts, "episodes": n,
               "success_rate": total_ok / max(n, 1), "failed_but_did_a_trained_task": total_old,
               "minutes": (time.time() - t0) / 60, "skills": args.skills, "commands": rows, "controls": controls}
    save_json(out / "results.json", summary)

    print(f"\n=== Composition test: {Path(args.ckpt).parent.name}, start positions "
          f"{args.first_init}-{args.first_init + args.starts - 1} ===")
    sk = " Picked + lifted (reached 'place it') |" if args.skills else ""
    print("| New command | Success | Failed but did a trained task instead (most common) |" + sk)
    print("|---|---|---|" + ("---|" if args.skills else ""))
    for r in rows:
        top = next(iter(r["trained_tasks_done_instead"]), "")
        print(f"| {r['command']} | {r['success']}/{r['episodes']} ({100 * r['rate']:.0f} %) | "
              f"{r['failed_but_did_a_trained_task']}" + (f' ("{top}")' if top else "") + " |"
              + ((f" {r['reached_place_skill']}/{r['episodes']} |" if r["as_skills"] else " (whole sentence) |")
                 if args.skills else ""))
    print(f"| **All** | **{total_ok}/{n} ({100 * total_ok / max(n, 1):.1f} %)** | {total_old} |" + (" |" if args.skills else ""))
    if controls:
        print("\nControls (TRAINED tasks run as skills):")
        for c in controls:
            print(f"  {c['command']}: {c['success']}/{c['episodes']} | picked + lifted {c['reached_place_skill']}/"
                  f"{c['episodes']}")
    print(f"[compose] saved {out / 'results.json'} ({summary['minutes']:.1f} min)", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
