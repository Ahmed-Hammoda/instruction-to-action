"""Let a trained policy drive and save how the teacher corrects its mistakes (see ita_sim/correct.py).

    python scripts/v2_correct.py --model outputs/v2_full2/best.pt --out ~/ita_data/corrections --demos 100 --workers 4

Can be stopped and started again like v2_generate.py. Check the result with v2_generate.py --check --replay 20.
"""
import argparse
import collections
import json
import multiprocessing as mp
import multiprocessing.connection
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_generate import read_list, report  # noqa: E402

RENEW = 60                    # a simulator process grows with every room it has seen, so it is replaced after so many seeds


def simulator(pipe, root, split):
    from ita_policy.held_out import HELD_OUT
    from ita_sim import EnvConfig, HouseEnv
    from ita_sim.correct import correct_demo
    env = HouseEnv(EnvConfig(split=split))

    def policy(obs, cameras):
        pipe.send(("look", obs, cameras))
        return pipe.recv()
    for _ in range(RENEW):
        seed = pipe.recv()
        if seed is None:
            return
        t = time.time()
        try:
            row = correct_demo(env, seed, root, policy, HELD_OUT)
        except Exception as e:                       # one bad seed must not end the run
            row = dict(seed=seed, saved=False, why=f"error {type(e).__name__}: {e}"[:200])
        pipe.send(("row", dict(row, sec=round(time.time() - t, 1))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--demos", type=int, default=100, help="how many corrected demos the folder should hold in the end")
    p.add_argument("--first-seed", type=int, default=6_000_000)
    p.add_argument("--split", default="train", choices=("train",))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep-free", type=float, default=5, help="end when the disk has fewer GB free than this")
    p.add_argument("--every", type=int, default=200)
    a = p.parse_args()
    import torch
    from ita_policy import Policy
    from ita_policy.agent import Agent, part_to_do
    root = Path(a.out).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for left in root.glob("[0-9]*/[0-9]*.tmp"):
        shutil.rmtree(left)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent = Agent(Policy.from_file(a.model, dev), dev)
    rows, ctx, seed, t0 = read_list(root), mp.get_context("spawn"), a.first_seed, time.time()
    first = saved = sum(r["saved"] for r in rows.values())
    sims, stop, again = {}, "", []                   # pipe -> [process, seed it works on]; again: seeds a process did not get to
    f = open(root / "seeds.jsonl", "a", encoding="utf8")
    f.write("\n" if rows else "")

    def start():
        ours, theirs = ctx.Pipe()
        proc = ctx.Process(target=simulator, args=(theirs, str(root), a.split), daemon=True)
        proc.start()
        theirs.close()
        sims[ours] = [proc, None]
        give(ours)

    def give(pipe):
        nonlocal seed
        while seed in rows:
            seed += 1
        if again:
            sims[pipe][1] = again.pop()
        else:
            sims[pipe][1], seed = seed, seed + 1
        try:
            pipe.send(sims[pipe][1])
        except (BrokenPipeError, ConnectionResetError):            # it has just done its last seed; the next wait sees that
            pass

    def end(pipe):
        """The process has done all its seeds, or it died."""
        proc, s = sims.pop(pipe)
        pipe.close(), proc.join(20)
        if s is None or s in rows:
            return
        if proc.exitcode == 0:
            again.append(s)
        else:
            rows[s] = dict(seed=s, saved=False, why="worker died")
            f.write(json.dumps(rows[s]) + "\n")
    for _ in range(a.workers):
        start()
    while sims:
        looks = []
        for pipe in mp.connection.wait(list(sims)):
            try:
                kind, *x = pipe.recv()
            except (EOFError, ConnectionResetError):
                end(pipe)
                if not stop:
                    start()
                continue
            if kind == "look":
                looks.append((pipe, x))
                continue
            r = x[0]
            rows[r["seed"]] = r
            saved += r["saved"]
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(rows) % a.every == 0:
                rate = (saved - first) / (time.time() - t0) * 3600
                print(f"{time.strftime('%H:%M')} saved {saved}/{a.demos} from {len(rows)} seeds, {rate:.0f} per hour, {(a.demos - saved) / max(rate, 1e-9):.1f} h left", flush=True)
            stop = stop or ("done" if saved >= a.demos else "STOP file found" if (root / "STOP").exists() else
                            f"less than {a.keep_free} GB free" if shutil.disk_usage(root).free < a.keep_free * 2**30 else "")
            if not stop:
                give(pipe)
                continue
            sims[pipe][1] = None
            try:
                pipe.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
        if looks:
            actions, _ = agent.act([x[0] for _, x in looks], [x[1] for _, x in looks])
            for (pipe, _), act in zip(looks, actions):
                pipe.send(part_to_do(act))
    f.close()
    if stop != "done":
        print("ended early:", stop)
    print(f"{saved - first} corrected demos in {(time.time() - t0) / 60:.1f} min")
    report(list(rows.values()))
    print("why the teacher took over:", dict(collections.Counter(r["reason"] for r in rows.values() if r["saved"]).most_common()))
    print("all seeds:", dict(collections.Counter(r.get("why", "saved")[:40] if not r["saved"] else "saved" for r in rows.values()).most_common(12)))


if __name__ == "__main__":
    main()
