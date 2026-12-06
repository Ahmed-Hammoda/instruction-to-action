"""Pieces shared by the training script (scripts/07_train_policy.py) and, later, the simulator evaluation.

1. The ACTION-HEAD SWITCH (`build_policy`). Every policy is used through the same three things:
       model                          an nn.Module (ObsEncoder + Transformer decoder + head)
       loss(model, batch)    -> ()    the training objective
       predict(model, obs)   -> (B, H, 7) normalised action chunk in [-1, 1]
   `loss` and `predict` take the model as an argument, so they work both for the model being trained and
   for its EMA copy. Adding flow matching later (Phase 2) means adding one more entry here; the training
   loop, the checkpoints and the simulator code do not change.

       "diffusion"   DiffusionPolicy: noise-prediction MSE, DDIM sampling (10 steps)
       "flow"        FlowMatchingPolicy: same network, velocity MSE on a straight noise->action path, Euler (10 steps)
       "regression"  RegressionPolicy: L1 on the chunk, one forward pass (the baseline)

2. EMA (exponential moving average) of the weights. After every optimiser step:
       ema = d * ema + (1 - d) * weights,      d = min(ema_decay, (1 + step) / (10 + step))
   The EMA copy is a smoothed average of the last ~1/(1-d) = 1000 steps; diffusion policies are evaluated
   with it because single-step weights are noisy. The warm-up formula keeps d small at the start, so the
   EMA does not stay stuck near the random initial weights.

3. Learning-rate schedule: linear warm-up, then cosine decay to 0 (same as the baseline).

4. Checkpoints: `save_checkpoint` / `load_policy` store the EMA weights + the config + the normalisation
   statistics + the policy name, so one .pt file is everything the simulator needs.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from ita.data.normalization import MinMaxNormalizer
from ita.diffusion.flow import FlowMatcher
from ita.diffusion.scheduler import NoiseScheduler
from ita.models.baseline import RegressionPolicy
from ita.models.policy import DiffusionPolicy, FlowMatchingPolicy

POLICY_NAMES = ("diffusion", "flow", "regression")


@dataclass
class Policy:
    name: str
    model: nn.Module
    loss: Callable[[nn.Module, dict], torch.Tensor]
    predict: Callable[..., torch.Tensor]            # predict(model, obs, generator=None)


def build_policy(name: str, cfg: dict, inference_steps: int | None = None, noise_scale: float = 1.0) -> Policy:
    """The action-head switch: policy name -> model + its loss + its sampler.
    inference_steps / noise_scale override the diffusion sampler at test time (diagnostics only)."""
    if name == "diffusion":
        dc = cfg["diffusion"]
        scheduler = NoiseScheduler(dc["num_train_steps"], dc["schedule"])
        steps = inference_steps or dc["num_inference_steps"]
        return Policy(name, DiffusionPolicy(cfg),
                      loss=lambda m, b: m.compute_loss(b, scheduler),
                      predict=lambda m, obs, generator=None: m.predict_action_chunk(
                          obs, scheduler, steps, generator=generator, noise_scale=noise_scale))
    if name == "flow":
        fc = cfg.get("flow", {})
        flow = FlowMatcher(fc.get("time_scale", 100.0))
        steps = inference_steps or fc.get("num_inference_steps", 10)
        return Policy(name, FlowMatchingPolicy(cfg),
                      loss=lambda m, b: m.compute_loss(b, flow),
                      predict=lambda m, obs, generator=None: m.predict_action_chunk(
                          obs, flow, steps, generator=generator))
    if name == "regression":
        return Policy(name, RegressionPolicy(cfg),
                      loss=lambda m, b: m.compute_loss(b),
                      predict=lambda m, obs, generator=None: m.predict_action_chunk(obs))
    raise ValueError(f"unknown policy {name!r}; choose one of {POLICY_NAMES}")


class EMA:
    """Exponential moving average of a model's weights (a frozen copy, always in eval mode)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - d)                                   # e = d * e + (1 - d) * p
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def warmup_cosine(opt: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """LR factor: linear 0 -> 1 over `warmup_steps`, then cosine 1 -> 0 at `total_steps`."""
    def factor(s: int) -> float:
        return min(1.0, (s + 1) / warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def save_checkpoint(path: str | Path, policy: Policy, weights: nn.Module, cfg: dict, state_norm: MinMaxNormalizer,
                    action_norm: MinMaxNormalizer, **info) -> None:
    torch.save({"policy": policy.name, "model": weights.state_dict(), "cfg": cfg,
                "state_norm": state_norm.state_dict(), "action_norm": action_norm.state_dict(), **info}, path)


def load_policy(path: str | Path, device: str | torch.device = "cpu", **sampler):
    """Checkpoint -> (Policy with the saved weights in eval mode, state normaliser, action normaliser, ckpt).
    `sampler` (inference_steps, noise_scale) is passed to build_policy."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = build_policy(ckpt.get("policy", "regression"), ckpt["cfg"], **sampler)
    policy.model.load_state_dict(ckpt["model"])
    policy.model.to(device).eval()
    state_norm = MinMaxNormalizer(ckpt["state_norm"]["min"], ckpt["state_norm"]["max"])
    action_norm = MinMaxNormalizer(ckpt["action_norm"]["min"], ckpt["action_norm"]["max"])
    return policy, state_norm, action_norm, ckpt
