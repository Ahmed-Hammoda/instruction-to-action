"""Let a trained policy do tasks in the simulator and count how often it succeeds.

    python scripts/v2_eval.py --model outputs/v2_20m/best.pt --split val --n 200
    python scripts/v2_eval.py --model ... --split train --n 200

train: rooms and object models it has seen, in new arrangements. val: rooms and object models it has never seen,
used to compare models. test: only for the final result, never to choose something.
"""
import argparse
import collections
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def simulator(pipe, split):
    """One simulator in its own process. Gets a seed or a list of actions, answers with what the robot sees."""
    from ita_sim import EnvConfig, HouseEnv, SceneError, tasks
    from ita_sim.scene import WRIST_CAM
    env = HouseEnv(EnvConfig(split=split))
    while (job := pipe.recv()) is not None:
        kind, x = job
        done, info = False, {}
        if kind == "seed":
            rng = np.random.default_rng([x, 1])
            words = tasks.balanced_words(rng, env.words, env.can_pick)
            try:
                obs = env.reset(x, room=int(rng.choice(env.rooms)), words=words)
            except SceneError:
                pipe.send(None)
                continue
            z0 = env.scene.centre(env.task.target)[2]
            lifted = False
        else:
            for a in x:
                obs, done, info = env.step(a)
                lifted |= bool(env.scene.centre(env.task.target)[2] > z0 + 0.04)
                if done:
                    break
            t = env.task
            info = dict(success=bool(info["success"]), hits=info["hits"], steps=info["steps"], lifted=lifted,
                        room=env.scene.room, command=t.command,
                        task=t.relation or "pick", object=t.target.item.word)
        cams = dict(scene=env.camera_info(), wrist=env.camera_info(WRIST_CAM))
        s = env.scene
        points = [s.to_base(s.centre(p)) if p else np.full(3, np.nan) for p in (env.task.target, env.task.dest)]
        pipe.send((obs, cams, done, info, np.stack(points)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--first-seed", type=int, default=0, help="demos use seeds from 100000 on, so these are new scenes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--execute", type=int, default=8, help="actions done from each chunk of 16 before looking again")
    p.add_argument("--no-skip", action="store_true", help="always do exactly --execute actions, also when all of them wait")
    p.add_argument("--out", default="", help="default: next to the model")
    a = p.parse_args()
    import torch
    from ita_policy import Policy
    from ita_policy.agent import Agent, part_to_do
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    agent = Agent(Policy.from_file(a.model, dev), dev)

    ctx, sims = mp.get_context("spawn"), []
    for _ in range(min(a.workers, a.n)):
        ours, theirs = ctx.Pipe()
        proc = ctx.Process(target=simulator, args=(theirs, a.split), daemon=True)
        proc.start()
        sims.append((ours, proc))
    seeds, results, none, cm, t0 = iter(range(a.first_seed, a.first_seed + a.n)), [], 0, [], time.time()

    def next_seed(pipe):
        s = next(seeds, None)
        pipe.send(None if s is None else ("seed", s))
        return s is not None
    active = [pipe for pipe, _ in sims if next_seed(pipe)]
    while active:
        waiting = []
        for pipe in list(active):
            r = pipe.recv()
            while r is None or r[2]:                       # no scene for this seed, or the task has ended
                none += r is None
                if r:
                    results.append(r[3])
                    if len(results) % 20 == 0:
                        print(f"{len(results)}: {np.mean([x['success'] for x in results]):.1%}", flush=True)
                if not next_seed(pipe):
                    active.remove(pipe)
                    break
                r = pipe.recv()
            else:
                waiting.append((pipe, r))
        if waiting:
            actions, found = agent.act([r[0] for _, r in waiting], [r[1] for _, r in waiting])
            for (pipe, r), act, f in zip(waiting, actions, found):
                pipe.send(("act", act[:a.execute] if a.no_skip else part_to_do(act, a.execute)))
                cm.append(100 * np.linalg.norm(f - r[4], axis=1))
    for _, proc in sims:
        proc.join(20)

    n, k = len(results), sum(r["success"] for r in results)
    q, z = k / n, 1.96                                     # Wilson interval: how sure the percentage is
    mid, half = (q + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / (1 + z * z / n)
    summary = dict(model=str(a.model), split=a.split, n=n, no_scene=none, success=q, low=mid - half, high=mid + half,
                   lifted=float(np.mean([r["lifted"] for r in results])),
                   clean=float(np.mean([r["success"] and not r["hits"] for r in results])),
                   object_cm=float(np.nanmean([c[0] for c in cm])), minutes=round((time.time() - t0) / 60, 1))
    for key in ("task", "object"):
        c = collections.defaultdict(list)
        for r in results:
            c[r[key]].append(r["success"])
        summary[key] = {w: f"{sum(v)}/{len(v)}" for w, v in sorted(c.items())}
    print(json.dumps(summary, indent=1))
    out = Path(a.out) if a.out else Path(a.model).with_name(f"eval_{Path(a.model).stem}_{a.split}.json")
    out.write_text(json.dumps(dict(summary, runs=results), indent=1))


if __name__ == "__main__":
    main()
