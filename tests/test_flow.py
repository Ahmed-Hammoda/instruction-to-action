"""Checks for ita/diffusion/flow.py (FlowMatcher) and FlowMatchingPolicy."""

import torch

from ita.diffusion.flow import FlowMatcher
from ita.models.policy import FlowMatchingPolicy
from ita.utils import load_config

B, T_O, H = 4, 2, 16


def test_interpolate_endpoints_and_target():
    torch.manual_seed(0)
    x0, noise = torch.randn(B, H, 7), torch.randn(B, H, 7)
    f = FlowMatcher()
    assert torch.allclose(f.interpolate(x0, noise, torch.zeros(B)), x0)
    assert torch.allclose(f.interpolate(x0, noise, torch.ones(B)), noise)
    mid = f.interpolate(x0, noise, torch.full((B,), 0.25))
    assert torch.allclose(mid, 0.75 * x0 + 0.25 * noise)
    # the velocity is the derivative of the path w.r.t. t
    t, dt = torch.full((B,), 0.3), 1e-3
    num = (f.interpolate(x0, noise, t + dt) - f.interpolate(x0, noise, t)) / dt
    assert torch.allclose(num, f.target(x0, noise), atol=1e-3)


def test_euler_with_the_true_velocity_recovers_the_data():
    """For one known data point x0 the exact velocity at (x, t) is (x - x0) / t: Euler must land on x0."""
    torch.manual_seed(0)
    x0 = torch.rand(B, H, 7) * 2 - 1
    out = FlowMatcher().sample(lambda x, t: (x - x0) / t.view(-1, 1, 1), (B, H, 7), num_steps=10)
    assert torch.allclose(out, x0, atol=1e-5)


def test_sample_seeded():
    f = FlowMatcher()
    fn = lambda x, t: torch.zeros_like(x)                                     # noqa: E731
    a = f.sample(fn, (B, H, 7), 5, generator=torch.Generator().manual_seed(1))
    b = f.sample(fn, (B, H, 7), 5, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


def _setup():
    torch.manual_seed(0)
    model = FlowMatchingPolicy(load_config())
    obs = {"img_scene": torch.randn(B, T_O, 384), "img_wrist": torch.randn(B, T_O, 384),
           "state": torch.randn(B, T_O, 8), "lang": torch.randn(B, 512)}
    batch = {"obs": obs, "actions": torch.rand(B, H, 7) * 2 - 1, "action_mask": torch.ones(B, H)}
    return model, batch, FlowMatcher()


def test_loss_is_masked_velocity_mse_and_trains_all_parameters():
    model, batch, f = _setup()
    batch["action_mask"][:, 12:] = 0
    model.eval()
    torch.manual_seed(1)
    loss = model.compute_loss(batch, f)
    torch.manual_seed(1)                                   # same random draws, same order as compute_loss
    x0 = batch["actions"]
    noise = torch.randn_like(x0)
    t = f.sample_time(B, "cpu")
    err = (model(batch["obs"], f.interpolate(x0, noise, t), f.model_time(t)) - (noise - x0)).pow(2)
    assert torch.allclose(loss, err[:, :12].mean(), atol=1e-6)
    model.train()
    model.compute_loss(batch, f).backward()
    assert not [n for n, p in model.named_parameters() if p.grad is None]


def test_predict_shape_range_seed():
    model, batch, f = _setup()
    model.eval()
    a = model.predict_action_chunk(batch["obs"], f, 10, generator=torch.Generator().manual_seed(3))
    b = model.predict_action_chunk(batch["obs"], f, 10, generator=torch.Generator().manual_seed(3))
    assert a.shape == (B, H, 7) and a.abs().max() <= 1 and torch.equal(a, b)
