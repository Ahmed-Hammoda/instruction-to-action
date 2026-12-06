"""Flow matching (rectified flow), written from scratch: the third action head (Step 13).

Same network as the diffusion policy, different training target and sampler.

Straight path between a clean action chunk x0 and pure noise x1 ~ N(0, I), with time t in [0, 1]:
    x_t = (1 - t) * x0 + t * x1                      (t = 0: clean actions, t = 1: pure noise)
Its velocity is constant along the path:
    v = dx_t / dt = x1 - x0
Training: t ~ Uniform(0, 1), the network predicts v from (observation, x_t, t); loss = MSE(v_pred, x1 - x0).
Sampling: start at x = x1 ~ N(0, I), t = 1, and integrate the predicted velocity back to t = 0 with Euler steps:
    x <- x - dt * v_pred(x, t),     dt = 1 / num_steps

Compared with diffusion (ita/diffusion/scheduler.py):
    diffusion   x_k = sqrt(abar_k) x0 + sqrt(1 - abar_k) eps   predict eps   DDIM: curved path, needs a schedule
    flow        x_t = (1 - t) x0 + t x1                         predict v     Euler: straight path, no schedule
Flow matching is what recent robot policies use (pi0, SmolVLA, GR00T N1).

The network's step embedding was built for diffusion steps 0..K-1; it receives t * time_scale (default 100),
so both heads see time values in the same range and the network is identical.
"""

from __future__ import annotations

from typing import Callable

import torch


class FlowMatcher:
    def __init__(self, time_scale: float = 100.0):
        self.time_scale = time_scale

    def sample_time(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """Training times t ~ Uniform(0, 1), shape (B,)."""
        return torch.rand(batch_size, device=device)

    @staticmethod
    def interpolate(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x_t = (1 - t) x0 + t noise; x0, noise (B, H, A), t (B,)."""
        t = t.view(-1, *([1] * (x0.dim() - 1)))
        return (1 - t) * x0 + t * noise

    @staticmethod
    def target(x0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """The velocity the network must predict: noise - x0."""
        return noise - x0

    def model_time(self, t: torch.Tensor) -> torch.Tensor:
        """What the network's step embedding receives."""
        return t * self.time_scale

    @torch.no_grad()
    def sample(self, v_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], shape: tuple,
               num_steps: int = 10, device: str | torch.device = "cpu",
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Euler integration from noise (t = 1) to actions (t = 0). v_fn(x, t_batch) gets t in [0, 1]."""
        x = torch.randn(shape, generator=generator, device=device)
        dt = 1.0 / num_steps
        for i in range(num_steps):
            t = 1.0 - i * dt
            x = x - dt * v_fn(x, torch.full((shape[0],), t, device=device))
        return x
