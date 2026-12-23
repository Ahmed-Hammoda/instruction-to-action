"""Let a trained policy do tasks in the simulator and count how often it succeeds.

    python scripts/v2_eval.py --model outputs/v2_20m/best.pt --split val --n 200
    python scripts/v2_eval.py --model ... --split train --n 200
    python scripts/v2_eval.py --model ... --split val --combos new --tasks 400 --first-seed 10000

Every task is judged in phases: right object chosen, object lifted, brought to the right place, finished.
train: rooms and object models it has seen, in new arrangements. val: rooms and object models it has never seen,
used to compare models. test: only for the final result, never to choose something.
--combos new: only combinations of object and place that were left out of training (ita_policy/held_out.json).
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


def nearest(env):
    """Index of the object closest to the hand, 0 is the wanted one."""
    s = env.scene
    hand = (s.spot.base + s.R_base @ env.arm.state().pos)[:2]
    return int(np.argmin([max(0, np.linalg.norm(s.centre(p)[:2] - hand) - p.radius) + 1e-3 * np.linalg.norm(s.centre(p)[:2] - hand)
                          for p in s.placed]))


def turn_needed(env):
    """Degrees the hand must turn to hold the object across its narrow side, and if the object is long."""
    from ita_sim.expert import Expert
    p, c = env.task.target, env.ctrl.rot[:, env.kin.close_axis]
    turn = np.degrees(abs(Expert(env)._grasp(p)[1] - np.arctan2(c[1], c[0])))
    return round(float(turn)), bool(max(p.size[:2]) > 1.15 * min(p.size[:2]))


def simulator(pipe, split, combos, film):
    """One simulator in its own process. Gets a seed or a list of actions, answers with what the robot sees."""
    from ita_policy.held_out import choose_words
    from ita_sim import EnvConfig, HouseEnv, SceneError
    from ita_sim.scene import WRIST_CAM
    from ita_sim.tasks import NEXT_TO
    env = HouseEnv(EnvConfig(split=split))
    while (job := pipe.recv()) is not None:
        kind, x = job
        done, info = False, {}
        if kind == "seed":
            rng = np.random.default_rng([x, 1])
            words = choose_words(rng, env.words, env.can_pick, combos)
            try:
                obs = env.reset(x, room=int(rng.choice(env.rooms)), words=words)
            except SceneError:
                pipe.send(None)
                continue
            z0 = [env.scene.centre(p)[2] for p in env.scene.placed]
            seed, closed_at, up, frames = x, None, [], []            # closed_at: object at the first closing; up: objects lifted
            (turn, long), extra = turn_needed(env), len(env.scene.placed)
        else:
            for a in x:
                if a[6] > 0 and closed_at is None:
                    closed_at = nearest(env)
                obs, done, info = env.step(a)
                up += [i for i, p in enumerate(env.scene.placed) if i not in up and env.scene.centre(p)[2] > z0[i] + 0.04]
                if film:
                    frames.append(np.concatenate([obs["scene"], obs["wrist"]], 1))
                if done:
                    break
            t = env.task
            there = None                                             # is it at the right place in the end?
            if t.dest:
                gap = np.linalg.norm(env.scene.centre(t.target)[:2] - env.scene.centre(t.dest)[:2])
                there = bool(0 in up and gap < t.target.radius + t.dest.radius + NEXT_TO)
            ok = bool(info["success"])                                # a finished task has passed every phase, also without a high lift
            info = dict(seed=seed, success=ok, hits=info["hits"], steps=info["steps"], lifted=ok or 0 in up,
                        right=ok or closed_at == 0 or bool(up and up[0] == 0), wrong_lifted=any(i > 0 for i in up),
                        there=there if there is None else ok or there,
                        room=env.scene.room, command=t.command, task=t.relation or "pick", object=t.target.item.word,
                        place=t.dest.item.word if t.dest else "", objects=extra, turn=turn, long=long)
            if done and film:
                import imageio
                name = f"{split}_{seed}_{'ok' if info['success'] else 'fail'}_{t.command.replace(' ', '_')}.mp4"
                imageio.mimsave(Path(film) / name, frames, fps=15, macro_block_size=16)
        cams = dict(scene=env.camera_info(), wrist=env.camera_info(WRIST_CAM))
        s = env.scene
        points = [s.to_base(s.centre(p)) if p else np.full(3, np.nan) for p in (env.task.target, env.task.dest)]
        pipe.send((obs, cams, done, info, np.stack(points)))


def sure(k, n, z=1.96):
    """Wilson interval: the true share lies in it with 95 % certainty, when all tasks are independent."""
    q = k / n
    mid, half = (q + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return mid - half, mid + half


def by_room(results, times=4000):
    """The same, but for new rooms: whole rooms are drawn again and again, because tasks of one room are alike."""
    rooms = collections.defaultdict(list)
    for r in results:
        rooms[r["room"]].append(r["success"])
    k, n = np.array([[sum(v), len(v)] for v in rooms.values()], float).T
    pick = np.random.default_rng(0).integers(len(k), size=(times, len(k)))
    return [float(x) for x in np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--tasks", type=int, default=0, help="number of valid tasks; takes as many seeds as needed (instead of --n)")
    p.add_argument("--seeds", default="", help="only these seeds, with commas")
    p.add_argument("--combos", default="all", choices=("all", "known", "new"))
    p.add_argument("--film", default="", help="folder for a video of every task")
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
    for _ in range(a.workers):
        ours, theirs = ctx.Pipe()
        proc = ctx.Process(target=simulator, args=(theirs, a.split, a.combos, a.film), daemon=True)
        proc.start()
        sims.append((ours, proc))
    seeds, results, none, cm, t0 = iter(range(a.first_seed, a.first_seed + a.n)), [], 0, [], time.time()
    if a.seeds:
        seeds = iter([int(s) for s in a.seeds.split(",")])
    if a.tasks:
        seeds = iter(range(a.first_seed, 100_000))         # from 100000 on come the seeds of the demos
    begun = 0

    def next_seed(pipe):
        # A task that has begun is always counted, or quick tasks (mostly successes) would be favoured at the end
        s = None if a.tasks and begun >= a.tasks else next(seeds, None)
        pipe.send(None if s is None else ("seed", s))
        return s is not None
    if a.film:
        Path(a.film).mkdir(parents=True, exist_ok=True)
    active, new = [pipe for pipe, _ in sims if next_seed(pipe)], set()
    new.update(active)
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
                new.add(pipe)
                r = pipe.recv()
            else:
                begun += pipe in new
                new.discard(pipe)
                waiting.append((pipe, r))
        if waiting:
            actions, found = agent.act([r[0] for _, r in waiting], [r[1] for _, r in waiting])
            for (pipe, r), act, f in zip(waiting, actions, found):
                pipe.send(("act", act[:a.execute] if a.no_skip else part_to_do(act, a.execute)))
                cm.append(100 * np.linalg.norm(f - r[4], axis=1))
    for _, proc in sims:
        proc.join(20)

    n, q = len(results), float(np.mean([r["success"] for r in results]))
    low, high = sure(sum(r["success"] for r in results), n)
    put = [r for r in results if r["there"] is not None]
    share = lambda rows, key: f"{sum(r[key] for r in rows)}/{len(rows)}"  # noqa: E731
    summary = dict(model=str(a.model), split=a.split, combos=a.combos, n=n, no_scene=none, success=q, low=low, high=high,
                   by_room=by_room(results), rooms=len({r["room"] for r in results}),
                   phases=dict(right_object=share(results, "right"),
                               right_object_with_others=share([r for r in results if r["objects"] > 1], "right"),
                               lifted=share(results, "lifted"), right_place=share(put, "there"),
                               right_place_if_lifted=share([r for r in put if r["lifted"]], "there"),
                               finished=share(results, "success")),
                   wrong_object_lifted=share(results, "wrong_lifted"),
                   long_object_big_turn=share([r for r in results if r["long"] and r["turn"] >= 60], "success"),
                   long_object_small_turn=share([r for r in results if r["long"] and r["turn"] < 60], "success"),
                   clean=float(np.mean([r["success"] and not r["hits"] for r in results])),
                   object_cm=float(np.nanmean([c[0] for c in cm])), minutes=round((time.time() - t0) / 60, 1))
    for key in ("task", "object"):
        summary[key] = {w: share([r for r in results if r[key] == w], "success") for w in sorted({r[key] for r in results})}
    print(json.dumps(summary, indent=1))
    out = Path(a.out) if a.out else Path(a.model).with_name(f"eval_{Path(a.model).stem}_{a.split}{'' if a.combos == 'all' else '_' + a.combos}.json")
    out.write_text(json.dumps(dict(summary, runs=results), indent=1))


if __name__ == "__main__":
    main()
