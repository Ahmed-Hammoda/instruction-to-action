"""One policy together with everything that belongs to its training.

Several learners can use the same batches in one program. That saves time, because the pictures are loaded and pass
the frozen vision encoder only once. Nothing else is shared: each learner has its own weights, optimizer, averaged
copy, files and random numbers, so it becomes exactly the same model as when it is trained alone (tested in
tests/test_v2_policy.py).
"""
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from ita_policy.model import Policy


class Learner:
    def __init__(self, config, out, scale, a, device="cuda", begin=""):
        """scale: mean and spread of the actions. a: settings with steps, lr, decay, ema and seed.
        begin: file of a trained policy whose weights are the start; parts that it does not have start new."""
        self.out, self.a, self.device = Path(out), a, device
        self.out.mkdir(parents=True, exist_ok=True)
        self.random, self.sums, self.since, self.step, self.best = None, {}, 0, 0, math.inf
        with self.own_random():
            torch.manual_seed(a.seed)
            self.net = Policy(config)
            for k, v in zip((self.net.a_mean, self.net.a_std), scale):
                k.copy_(v)
            if begin:
                old = torch.load(begin, map_location="cpu", weights_only=True)["policy"]
                left = self.net.load_state_dict(old["weights"], strict=False)
                assert not left.unexpected_keys and {k.split(".")[0] for k in left.missing_keys} <= {"turner", "angle", "ender", "over", "roles", "runs", "kind_fine", "aimer", "next"}, left
                if "kind_fine" in left.missing_keys:                           # at first it is taken for another close look
                    self.net.kind_fine.data.copy_(self.net.kind_close.data)
            self.net.to(device).train()
            self.ema = Policy(config).to(device).requires_grad_(False).eval()
        self.ema.load_state_dict(self.net.state_dict())
        q = list(self.net.parameters())
        self.opt = torch.optim.AdamW([dict(params=[x for x in q if x.dim() > 1], weight_decay=a.decay),
                                      dict(params=[x for x in q if x.dim() < 2], weight_decay=0.0)], a.lr, (0.9, 0.95))
        warm = min(1000, a.steps // 10 + 1)
        self.plan = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda i: min(1, (i + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, i / a.steps)))))
        self._continue()

    @contextmanager
    def own_random(self):
        """Inside, random numbers come from this learner's own row; outside nothing has changed."""
        gpu = str(self.device).startswith("cuda")
        before = torch.get_rng_state(), torch.cuda.get_rng_state() if gpu else None
        if self.random:
            torch.set_rng_state(self.random[0])
            if gpu:
                torch.cuda.set_rng_state(self.random[1])
        try:
            yield
        finally:
            self.random = torch.get_rng_state(), torch.cuda.get_rng_state() if gpu else None
            torch.set_rng_state(before[0])
            if gpu:
                torch.cuda.set_rng_state(before[1])

    def learn(self, o, b, amp):
        with self.own_random():
            with amp:
                m = self.net.losses(o, b["actions"], b["valid"], b["points"], b.get("turn"), b.get("finished"), b.get("ask_for"), b.get("aim"))
            self.opt.zero_grad(set_to_none=True)
            m["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step(), self.plan.step()
        self.step, self.since = self.step + 1, self.since + 1
        keep = min(self.a.ema, self.step / (self.step + 10))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), 1 - keep)
        for k, v in m.items():
            self.sums[k] = self.sums.get(k, 0) + v.detach()

    def report(self, row, score, copy=False):
        """After a check. score: lower is better. copy: also keep this version under its own name."""
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        files = dict(policy=self.ema.state_for_file(), step=self.step, result=row)
        if score < self.best:
            self.best = score
            _write(files, self.out / "best.pt")
        if copy:
            _write(files, self.out / f"step_{self.step:06d}.pt")
        self.sums, self.since = {}, 0

    def save(self):
        """Everything that is needed to go on as if nothing had happened. The save before this one is kept too."""
        s = dict(net=self.net.state_dict(), ema=self.ema.state_for_file(), opt=self.opt.state_dict(),
                 plan=self.plan.state_dict(), step=self.step, best=self.best, random=self.random, sums=self.sums,
                 since=self.since)
        if (self.out / "last.pt").exists():
            (self.out / "last.pt").replace(self.out / "previous.pt")
        _write(s, self.out / "last.pt")

    def _continue(self):
        for name in ("last.pt", "previous.pt"):
            if not (self.out / name).exists():
                continue
            try:
                s = torch.load(self.out / name, map_location=self.device, weights_only=True)
                break
            except Exception as e:                                             # a damaged file: use the one before it
                print(f"{self.out / name} cannot be read ({type(e).__name__})", flush=True)
        else:
            if any(self.out.glob("*.pt")):
                raise RuntimeError(f"nothing in {self.out} can be read; move it away to start again")
            return
        assert s["ema"]["config"] == self.ema.state_for_file()["config"], "this folder holds a model with other settings"
        self.net.load_state_dict(s["net"]), self.ema.load_state_dict(s["ema"]["weights"])
        self.opt.load_state_dict(s["opt"]), self.plan.load_state_dict(s["plan"])
        self.step, self.best = s["step"], s["best"]
        self.sums, self.since = s.get("sums", {}), s.get("since", 0)
        if s.get("random"):
            self.random = tuple(None if x is None else x.cpu() for x in s["random"])


def _write(data, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(data, f)
        f.flush(), os.fsync(f.fileno())
    tmp.replace(path)                                                          # never half a file
