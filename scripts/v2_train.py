"""Train the version 2 policy.

    python scripts/v2_train.py --data ~/ita_data/packed --out outputs/v2_20m
    python scripts/v2_train.py --data ... --out ... --vision siglip2 --head flow --size 100m
    python scripts/v2_train.py --data ... --out ... --head mixture,mixture+memory,mixture+memory+close

The same line continues a stopped run, with the same batches and random numbers as if it had never stopped. best.pt has
the lowest error on demos kept out of training (from new rooms with --check-data). These numbers only show whether
learning works; the real test is success in the simulator, also for the versions step_*.pt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_policy import SIZES, PolicyConfig  # noqa: E402
from ita_policy.agent import Agent  # noqa: E402
from ita_policy.change import change, loose_camera  # noqa: E402
from ita_policy.data import Demos, Order  # noqa: E402
from ita_policy.held_out import HELD_OUT  # noqa: E402
from ita_policy.learner import Learner  # noqa: E402


def check(agent, learners, loader):
    """Errors on demos kept out of training, for every learner. The random numbers are fixed, so checks can be compared."""
    total, n = [{} for _ in learners], 0
    for batch in loader:
        o, b = agent.prepare(batch)
        ok, real, near = b["valid"].float(), b["points"].isfinite().all(-1), lambda found, p: ((found.float() - p)[:, 0].norm(dim=-1) < 0.06).float().mean()
        for x, t in zip(learners, total):
            with torch.random.fork_rng(), torch.no_grad(), agent.amp:
                torch.manual_seed(n)
                m = x.ema.losses(o, b["actions"], b["valid"], b["points"], b["turn"], b["finished"], b.get("ask_for"), b["aim"])
                a, found, over = x.ema.act(o, over=True)
                m["found_right"] = near(found, b["points"])                    # the wanted object, less than 6 cm wrong
                known = b["aim"].isfinite().all(-1)
                if x.net.c.aim and known.any():                                # the exact place where the fingers move next, in cm
                    m["aim_cm"] = 100 * (x.ema.encode(o)[5].float() - b["aim"])[known].norm(dim=-1).mean()
                if "ask_for" in b:
                    m["ask_right"] = near(x.ema.encode(dict(o, words=b["ask_for"][0], keep=b["ask_for"][1]))[2], b["ask_points"])
                if over is not None:                                           # share of the finished / not finished pictures it sees as such
                    for name, k in (("over_seen", 1), ("over_quiet", 0)):
                        m[name] = (((over > 0.5) == (k == 1)) & (b["finished"] == k)).sum() / (b["finished"] == k).sum().clamp(min=1)
            err = (a.float() - b["actions"]).abs()
            m["action_error"] = (err[..., :6].mean(-1) * ok).sum() / ok.sum()
            m["grip_right"] = (((a[..., 6] > 0) == (b["actions"][..., 6] > 0)) * ok).sum() / ok.sum()
            m["object_cm"] = 100 * (found.float() - b["points"].nan_to_num()).norm(dim=-1)[real].mean()
            for k, v in m.items():
                t[k] = t.get(k, 0) + float(v) * len(ok)
        n += len(ok)
    return [{k: round(v / n, 5) for k, v in t.items()} for t in total]


def check_turning(agent, learners, loader):
    """Only examples in which the hand has to turn. The mean error over all directions cannot show it when it never does.

    turn_follow: 0 it never turns, 1 it turns as far as the teacher. right_way: share turned in the teacher's direction, 0.5
    is a coin flip. angle_right: share with less than 15 degrees error, 0.17 is guessing.
    """
    total = [[] for _ in learners]
    for batch in loader:
        o, b = agent.prepare(batch)
        ok = b["valid"].float()
        teacher = (b["actions"][..., 5] * ok).sum(1)
        for x, t in zip(learners, total):
            with torch.no_grad(), agent.amp:
                mine, angle = (x.ema.act(o)[0][..., 5].float() * ok).sum(1), x.ema.encode(o)[3]
            sums = [float((mine * teacher).sum()), float((teacher ** 2).sum()), 0.0, len(ok), float((mine * teacher > 0).sum())]
            if angle is not None:
                wrong = 0.5 * torch.atan2(angle[:, 1], angle[:, 0]).float() - b["turn"]
                wrong = (wrong + torch.pi / 2) % torch.pi - torch.pi / 2
                sums[2] = float((wrong.abs() < 0.2618).sum())
            t.append(sums)
    rows = [torch.tensor(t).sum(0) for t in total]
    return [dict(turn_follow=round(float(r[0] / r[1]), 4), right_way=round(float(r[4] / r[3]), 4),
                 angle_right=round(float(r[2] / r[3]), 4)) for r in rows]


def check_fixing(agent, learners, loader):
    """Only examples in which the hand is beside its place and has to go sideways. back_follow: 0 it does not go there, 1 it goes as
    far as the teacher in the same direction."""
    total = [[0.0, 0.0] for _ in learners]
    for batch in loader:
        o, b = agent.prepare(batch)
        ok = b["valid"].float()[..., None]
        teacher = (b["actions"][..., :2] * ok).sum(1)
        for x, t in zip(learners, total):
            with torch.no_grad(), agent.amp:
                mine = (x.ema.act(o)[0][..., :2].float() * ok).sum(1)
            t[0], t[1] = t[0] + float((mine * teacher).sum()), t[1] + float((teacher ** 2).sum())
    return [dict(back_follow=round(a / max(b, 1e-9), 4)) for a, b in total]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, nargs="+", help="one or more folders made by v2_pack.py")
    p.add_argument("--out", required=True)
    p.add_argument("--check-data", default=[], nargs="*", help="packed demos of rooms and objects that are never trained; decides which version is best")
    p.add_argument("--size", default="20m", choices=SIZES)
    p.add_argument("--vision", default="dinov2", help="dinov2, dinov3, siglip2, or two: dinov2,siglip2")
    p.add_argument("--head", default="regression", help="regression, flow or mixture, with +memory, +close, +fine, +turn, +finish, +aim, +belt and +apart; several with a comma are trained side by side")
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--every", type=int, default=2000, help="steps between checks")
    p.add_argument("--save", type=int, default=1000, help="steps between saves; after a stop at most this much is done again")
    p.add_argument("--copy", type=int, default=10_000, help="steps between versions that are kept, for tests in the simulator")
    p.add_argument("--stop-at", type=int, default=0, help="end at this step but plan for --steps (tests)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--part", default="train", choices=("train", "all"), help="all: also learn the check demos (tests only)")
    p.add_argument("--leave-out", action="store_true", help="do not train the combinations of ita_policy/held_out.json")
    p.add_argument("--begin", default="", help="start from the weights of this trained policy")
    p.add_argument("--turns", type=int, default=1, help="how often examples with a turn of the hand come in every round")
    p.add_argument("--early-turns", type=int, default=None, help="the same for turns far away from the object; 0 leaves them out")
    p.add_argument("--fixes", type=int, default=1, help="how often the steps come in which the hand goes sideways from beside a place to it")
    p.add_argument("--firm", action="store_true", help="leave out older demos in which a button is not held")
    p.add_argument("--repeat", type=int, nargs="*", default=[], help="one number per --data folder: so often its examples come in every round")
    p.add_argument("--objects", default="", help="file of v2_objects.py, or saved: also ask for the other objects in every picture")
    p.add_argument("--loose-camera", action="store_true", help="the place of the fixed camera is given a little wrong, as on a real table")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-gb", type=float, default=0, help="never use more GPU memory than this (shared machines)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.gpu_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    out, data, without = Path(a.out).expanduser(), [Path(d).expanduser() for d in a.data], HELD_OUT if a.leave_out else ()
    rule = dict(firm=a.firm, without=without, early_turns=a.early_turns, objects=a.objects)
    train, val = Demos(data, a.part, turns=a.turns, repeat=a.repeat, fixes=a.fixes, **rule), Demos(data, "val", **rule)
    new = Demos([Path(d).expanduser() for d in a.check_data], "all", **rule) if a.check_data else None
    if a.objects:
        for d in (val, new) if new else (val,):
            d.sentences = train.sentences
        print(f"objects known in {sum(x is not None for x in train.table)} of {len(train.table)} demos, {sum(map(len, train.sentences.values()))} sentences", flush=True)
    scale, heads = train.action_scale(), a.head.split(",")
    learners = []
    for name in heads:
        h, *more = name.split("+")
        begin = a.begin if "new" not in more else ""                           # +new: do not use --begin
        more = [m for m in more if m != "new"]
        assert set(more) <= {"memory", "close", "fine", "turn", "finish", "aim", "apart", "belt"}, name
        c = PolicyConfig(**SIZES[a.size], vision=tuple(a.vision.split(",")), head=h, dropout=a.dropout, **{m: True for m in more})
        learners.append(Learner(c, out / name.replace("+", "_") if len(heads) > 1 else out, scale, a, dev, begin))
        learners[-1].name = name
    assert len({x.net.c.apart for x in learners}) == 1, "all or none with +apart: they share the words"
    agent = Agent(learners[0].ema, dev, any(x.net.c.close for x in learners), any(x.net.c.fine for x in learners))  # only its encoders are used here
    for x in learners:
        (x.out / "settings.json").write_text(json.dumps(dict(vars(a), head=x.name), indent=1))
        print(f"{x.name}: {sum(q.numel() for q in x.net.parameters()) / 1e6:.1f} M parameters, starting at step {x.step}")
    print(f"{len(train.demos)} demos, {len(train)} examples; to check: {len(val.demos)} demos from training rooms, "
          f"{len(new.demos) if new else 0} from new rooms; {len(train.turning)} examples turn, {len(train.fixing)} go back over the place", flush=True)

    def some(d, among=None, most=4096):
        among = torch.arange(len(d)) if among is None else torch.from_numpy(among)
        few = among[torch.randperm(len(among), generator=torch.Generator().manual_seed(0))[:most]].tolist()
        return torch.utils.data.DataLoader(torch.utils.data.Subset(d, few), a.batch, num_workers=a.workers, pin_memory=dev == "cuda")
    start, stop = min(x.step for x in learners), a.stop_at or a.steps
    batches = torch.utils.data.DataLoader(train, batch_sampler=Order(len(train), a.batch, a.seed, start, stop), num_workers=a.workers,
                                          pin_memory=dev == "cuda", generator=torch.Generator().manual_seed(a.seed))
    t0, since, dice = time.time(), start, torch.Generator(dev)
    for step, batch in enumerate(batches, start + 1):
        dice.manual_seed(1_000_003 * a.seed + step)                            # the same changes after a stop
        o, b = agent.prepare(batch, lambda x, K: change(x, K, dice), (lambda pos, rot: loose_camera(pos, rot, dice)) if a.loose_camera else None)
        for x in learners:
            if x.step < step:                                                  # after a stop one can be ahead of the other
                x.learn(o, b, agent.amp)
        if step % a.every == 0 or step == a.steps:
            speed = round((step - since) / (time.time() - t0), 2)
            old = check(agent, learners, some(val)) if len(val) else [{}] * len(learners)
            fresh = check(agent, learners, some(new)) if new else [{}] * len(learners)
            for d, rows in ((val, old), (new, fresh)):
                if d and len(d.fixing):                                        # the way back over the place: how much of it does it go?
                    for r, more in zip(rows, check_fixing(agent, learners, some(d, d.fixing, 1024))):
                        r.update(more)
                for name, few in (("", d.turning), ("begin_", d.beginning)) if d else ():      # begin_: nothing to copy yet
                    if len(few):
                        for r, more in zip(rows, check_turning(agent, learners, some(d, few, 1024))):
                            r.update({name + k: v for k, v in more.items()})
            for x, u, v in zip(learners, old, fresh):
                row = dict(step=step, per_sec=speed, **{f"train_{k}": round(float(s) / x.since, 5) for k, s in x.sums.items()},
                           **u, **{f"new_{k}": s for k, s in v.items()})
                x.report(row, row.get("new_action_error", row.get("action_error", row["train_loss"])), step % a.copy == 0 or step == a.steps)
                print(x.name, row, flush=True)
            t0, since = time.time(), step
        if step % a.save == 0 or step in (a.steps, stop):
            for x in learners:
                x.save()


if __name__ == "__main__":
    main()
