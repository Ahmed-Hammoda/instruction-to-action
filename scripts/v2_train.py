"""Train the version 2 policy.

    python scripts/v2_train.py --data ~/ita_data/packed --out outputs/v2_20m
    python scripts/v2_train.py --data ... --out ... --vision siglip2 --head flow --size 100m

The same line continues a stopped run: everything is saved at every check. best.pt has the lowest error on demos
kept out of training. These numbers only show whether learning works; the real test is success in the simulator.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_policy import SIZES, Policy, PolicyConfig  # noqa: E402
from ita_policy.agent import Agent  # noqa: E402
from ita_policy.data import Demos  # noqa: E402


def change_pictures(x):
    """Random brightness, contrast and colour strength for each picture."""
    x = x.float()
    b, c, s = (1 + (torch.rand(3, len(x), 1, 1, 1, device=x.device) - 0.5) * 0.5).unbind(0)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * s
    mid = x.mean((1, 2, 3), keepdim=True)
    return ((mid + (x - mid) * c) * b).clamp(0, 255)


@torch.no_grad()
def check(agent, loader):
    """Errors on the kept-out demos. The random numbers are fixed, so checks can be compared."""
    net, total, n = agent.policy.eval(), {}, 0
    state = torch.random.get_rng_state()
    torch.manual_seed(0)
    for batch in loader:
        o, b = agent.prepare(batch)
        with agent.amp:
            m = net.losses(o, b["actions"], b["valid"], b["points"])
            a, found = net.act(o)
        ok, err = b["valid"].float(), (a.float() - b["actions"]).abs()
        real = b["points"].isfinite().all(-1)
        m["action_error"] = (err[..., :6].mean(-1) * ok).sum() / ok.sum()
        m["grip_right"] = (((a[..., 6] > 0) == (b["actions"][..., 6] > 0)) * ok).sum() / ok.sum()
        m["object_cm"] = 100 * (found.float() - b["points"].nan_to_num()).norm(dim=-1)[real].mean()
        for k, v in m.items():
            total[k] = total.get(k, 0) + float(v) * len(ok)
        n += len(ok)
    torch.random.set_rng_state(state)
    net.train()
    return {k: v / n for k, v in total.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="20m", choices=SIZES)
    p.add_argument("--vision", default="dinov2", help="dinov2, dinov3, siglip2, or two: dinov2,siglip2")
    p.add_argument("--head", default="regression", choices=("regression", "flow", "mixture"))
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--every", type=int, default=2000, help="steps between checks")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--part", default="train", choices=("train", "all"), help="all: also learn the check demos (tests only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-gb", type=float, default=0, help="never use more GPU memory than this (shared machines)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.gpu_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    train, val = Demos(Path(a.data).expanduser(), a.part), Demos(Path(a.data).expanduser(), "val")
    net = Policy(PolicyConfig(**SIZES[a.size], vision=tuple(a.vision.split(",")), head=a.head, dropout=a.dropout))
    for k, v in zip((net.a_mean, net.a_std), train.action_scale()):
        k.copy_(v)
    agent = Agent(net, dev)
    ema = Policy(net.c).to(dev).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    big = [q for q in net.parameters() if q.dim() > 1]
    opt = torch.optim.AdamW([dict(params=big, weight_decay=a.decay),
                             dict(params=[q for q in net.parameters() if q.dim() < 2], weight_decay=0.0)], a.lr, (0.9, 0.95))
    warm = min(1000, a.steps // 10 + 1)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, i / a.steps)))))
    step, best = 0, math.inf
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location=dev, weights_only=True)
        assert s["ema"]["config"] == ema.state_for_file()["config"], "this folder holds a model with other settings"
        net.load_state_dict(s["net"]), ema.load_state_dict(s["ema"]["weights"])
        opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        step, best = s["step"], s["best"]
    print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f} M parameters, {len(train.demos)} demos, {len(train)} "
          f"examples, {len(val.demos)} demos to check, starting at step {step}", flush=True)
    (out / "settings.json").write_text(json.dumps(vars(a), indent=1))

    def loader(data, shuffle):
        return torch.utils.data.DataLoader(data, a.batch, shuffle=shuffle, num_workers=a.workers, drop_last=shuffle and len(data) > a.batch,
                                           pin_memory=dev == "cuda", persistent_workers=a.workers > 0 and shuffle)
    few = torch.utils.data.Subset(val, torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:4096].tolist())
    batches, t0, sums, since = loader(train, True), time.time(), {}, 0
    while step < a.steps:
        for batch in batches:
            o, b = agent.prepare(batch, change_pictures)
            with agent.amp:
                m = net.losses(o, b["actions"], b["valid"], b["points"])
            opt.zero_grad(set_to_none=True)
            m["loss"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(), plan.step()
            step, since = step + 1, since + 1
            keep = min(a.ema, step / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - keep)
            for k, v in m.items():
                sums[k] = sums.get(k, 0) + v.detach()
            if step % a.every == 0 or step == a.steps:
                row = dict(step=step, **{f"train_{k}": round(float(v) / since, 5) for k, v in sums.items()})
                row["per_sec"] = round(since / (time.time() - t0), 2)
                agent.policy = ema
                row.update({k: round(v, 5) for k, v in check(agent, loader(few, False)).items()} if len(val) else {})
                agent.policy = net
                with open(out / "log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
                score = row.get("action_error", row["train_loss"])
                files = dict(policy=ema.state_for_file(), step=step, result=row)
                if score < best:
                    best = score
                    torch.save(files, out / "best.pt")
                s = dict(net=net.state_dict(), ema=ema.state_for_file(), opt=opt.state_dict(), plan=plan.state_dict(),
                         step=step, best=best)
                torch.save(s, out / "last.tmp")
                (out / "last.tmp").replace(out / "last.pt")                    # never half a file
                t0, sums, since = time.time(), {}, 0
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
