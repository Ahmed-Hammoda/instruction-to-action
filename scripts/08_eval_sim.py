"""Measure the task success rate of a policy in the LIBERO simulator (Step 11).

    python scripts/08_eval_sim.py --ckpt outputs/diffusion_libero_goal/best.pt         # 10 tasks x 50 starts
    python scripts/08_eval_sim.py --ckpt outputs/regression_libero_goal/best.pt
    python scripts/08_eval_sim.py --replay                                             # "if-else" baseline
    python scripts/08_eval_sim.py --ckpt ... --tasks 0 1 --episodes-per-task 5         # quick test

Every task of the suite is run from its first --episodes-per-task fixed initial states (LIBERO ships 50).
--replay: the "if-else" baseline. For each instruction, replay the actions of ONE recorded human demo
open loop. It also checks our action conventions: the robot arm must follow the demo's recorded
end-effector path (printed as the mean position error in cm).

Writes to --out (default outputs/eval/<policy>_<suite>/):
    results.json       success rate per task and overall, every episode, inference time
    progress.jsonl     every finished episode, saved at once: a run that was interrupted (crash, restart,
                       sleeping laptop) continues from there when the same command is started again
    videos/            the first --videos initial states of every task, named ..._success.mp4 / _fail.mp4
                       (left: scene camera, right: wrist camera, both upright)
"""

import argparse
import ctypes
import os
import time
from pathlib import Path

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)       # no multi-GB core dump if something crashes

import numpy as np  # noqa: E402

from ita.eval.rollout import (Episode, LearnedPolicy, ReplayPolicy, run_episodes, save_json,  # noqa: E402
                              summarize)
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402


def replay_demos(suite: str, repo_id: str) -> tuple[dict, dict]:
    """instruction -> actions (T, 7) and states (T, 8) of the first recorded demo of each task of `suite`."""
    from ita.data.embed import dataset_root, load_lowdim, load_tasks, sim_task_names, sim_to_dataset_tasks
    root = dataset_root(repo_id)
    lowdim, tasks = load_lowdim(root), load_tasks(root)
    names = sim_task_names(suite)
    acts, states = {}, {}
    for name, ti in zip(names, sim_to_dataset_tasks(suite, None, tasks)):
        ep = min(e for e, d in lowdim.items() if d["task_index"] == ti)
        acts[name], states[name] = lowdim[ep]["action"], lowdim[ep]["state"]
    return acts, states


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="checkpoint written by scripts/07_train_policy.py")
    g.add_argument("--replay", action="store_true", help="the if-else baseline: replay one human demo per task")
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="simulator task ids (default: all)")
    p.add_argument("--episodes-per-task", type=int, default=None, help="default: eval.episodes_per_task (50)")
    p.add_argument("--workers", type=int, default=8, help="simulators running in parallel (CPU processes)")
    p.add_argument("--videos", type=int, default=2, help="save videos of the first N initial states per task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddim-steps", type=int, default=None, help="diffusion only: override the 10 DDIM steps")
    p.add_argument("--noise-scale", type=float, default=1.0,
                   help="diffusion only: scale of the starting noise (0 = deterministic sampler)")
    p.add_argument("--execute-steps", type=int, default=None,
                   help="actions executed from each predicted chunk before looking again (default: eval.execute_steps, 8)")
    p.add_argument("--first-init", type=int, default=0,
                   help="first initial state (e.g. 20: states 20.. are never used by the reported results)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config()
    ev = cfg["eval"]
    from ita.data.embed import sim_task_names
    names = sim_task_names(args.suite)
    task_ids = args.tasks if args.tasks else list(range(len(names)))
    n_eps = args.episodes_per_task or ev["episodes_per_task"]
    exec_steps = args.execute_steps or ev["execute_steps"]
    inits = range(args.first_init, args.first_init + n_eps)

    if args.replay:
        demos, demo_states = replay_demos(args.suite, cfg["data"]["repo_id"])
        policy, label = ReplayPolicy(demos, ev["execute_steps"]), "replay"
    else:
        policy = LearnedPolicy(args.ckpt, cfg["data"]["cache_dir"], seed=args.seed, execute_steps=exec_steps,
                               inference_steps=args.ddim_steps, noise_scale=args.noise_scale)
        label = Path(args.ckpt).parent.name.replace(f"_{args.suite}", "")
        if Path(args.ckpt).stem not in ("best",):
            label += f"_{Path(args.ckpt).stem}"
        if args.ddim_steps:
            label += f"_ddim{args.ddim_steps}"
        if args.noise_scale != 1.0:
            label += f"_noise{args.noise_scale:g}"
        if args.execute_steps:
            label += f"_exec{args.execute_steps}"
        if args.first_init:
            label += f"_init{args.first_init}"
    out = Path(args.out or PROJECT_ROOT / "outputs" / "eval" / f"{label}_{args.suite}")
    episodes = [Episode(args.suite, t, i, names[t],
                        video=str(out / "videos" / f"task{t}_init{i}") if i - args.first_init < args.videos else None)
                for t in task_ids for i in inits]
    print(f"[eval] {label} on {args.suite}: {len(task_ids)} tasks x {n_eps} initial states = {len(episodes)} "
          f"episodes, {args.workers} simulators in parallel", flush=True)

    t0 = time.time()
    tag = "replay" if args.replay else f"{Path(args.ckpt).resolve()}@{os.path.getmtime(args.ckpt):.0f}"
    done = run_episodes(policy, episodes, args.workers, flip=ev["flip_sim_images"],
                        log=lambda s: print(s, flush=True), progress=out / "progress.jsonl",
                        tag=f"{tag}|{args.seed}|{args.ddim_steps}|{args.noise_scale}" + (f"|{exec_steps}" if args.execute_steps else ""))
    res = summarize(done)
    res.update({"policy": label, "suite": args.suite, "ckpt": args.ckpt, "minutes": (time.time() - t0) / 60,
                "execute_steps": exec_steps, "first_init": args.first_init, "ddim_steps": args.ddim_steps, "noise_scale": args.noise_scale})

    if args.replay:   # convention check: does the arm follow the demo's recorded end-effector path?
        errs = []
        for e in done:
            if e.init_index == 0:
                ref = demo_states[e.instruction]
                for k, s in enumerate(e.extra.get("states", [])):   # (not kept for resumed episodes)
                    t = k * ev["execute_steps"]
                    if t < len(ref):
                        errs.append(np.linalg.norm(s[:3] - ref[t, :3]))
        res["replay_eef_error_cm"] = float(np.mean(errs) * 100)
    else:              # inference time for ONE observation (what the live robot pays per chunk)
        dummy = [[{"scene": np.zeros((256, 256, 3), np.uint8), "wrist": np.zeros((256, 256, 3), np.uint8),
                   "state": np.zeros(8, np.float32)}] * 2]
        policy.times_ms.clear()
        for _ in range(25):
            policy.act(dummy, [names[0]])
        single = [ms for _, ms in policy.times_ms[5:]]
        res["inference_ms_per_chunk"] = {"mean": float(np.mean(single)), "std": float(np.std(single)),
                                         "note": "batch 1: 4 DINOv2 images + policy (10 DDIM steps for diffusion)"}
    save_json(out / "results.json", res)

    print(f"\n{'task':>4}  {'success':>8}  instruction", flush=True)
    for t, r in res["per_task"].items():
        print(f"{t:>4}  {r['successes']:>3}/{r['n']:<3} {r['success_rate']:>5.0%}  {r['instruction']}")
    print(f"\n[result] {label}: mean success rate {res['success_rate']:.1%} over {res['n_episodes']} episodes "
          f"({res['minutes']:.1f} min)")
    if "replay_eef_error_cm" in res:
        print(f"[check] replayed demo vs recorded arm path: mean end-effector error "
              f"{res['replay_eef_error_cm']:.1f} cm")
    if "inference_ms_per_chunk" in res:
        print(f"[time] one action chunk (batch 1): {res['inference_ms_per_chunk']['mean']:.1f} "
              f"± {res['inference_ms_per_chunk']['std']:.1f} ms")
    print(f"[saved] {out / 'results.json'}", flush=True)
    os._exit(0)                                       # skip EGL teardown


if __name__ == "__main__":
    main()
