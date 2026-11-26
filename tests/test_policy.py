"""Checks for ita/models/policy.py (DiffusionPolicy) on random inputs with the real config shapes."""

import torch

from ita.diffusion.scheduler import NoiseScheduler
from ita.models.policy import DiffusionPolicy
from ita.utils import load_config

B, T_O, H = 4, 2, 16


def _setup():
    torch.manual_seed(0)
    cfg = load_config()
    model = DiffusionPolicy(cfg)
    obs = {"img_scene": torch.randn(B, T_O, 384), "img_wrist": torch.randn(B, T_O, 384),
           "state": torch.randn(B, T_O, 8), "lang": torch.randn(B, 512)}
    batch = {"obs": obs, "actions": torch.rand(B, H, 7) * 2 - 1, "action_mask": torch.ones(B, H)}
    return cfg, model, batch, NoiseScheduler(cfg["diffusion"]["num_train_steps"])


def test_forward_shape():
    _, model, batch, _ = _setup()
    out = model(batch["obs"], torch.randn(B, H, 7), torch.randint(0, 100, (B,)))
    assert out.shape == (B, H, 7)


def test_encode_once_equals_forward():
    """predict_action_chunk reuses one memory for every step; that must equal a full forward pass."""
    _, model, batch, _ = _setup()
    model.eval()
    x, t = torch.randn(B, H, 7), torch.randint(0, 100, (B,))
    assert torch.allclose(model(batch["obs"], x, t), model.denoise(model.encode(batch["obs"]), x, t), atol=1e-6)


def test_timestep_changes_prediction():
    _, model, batch, _ = _setup()
    model.eval()
    x = torch.randn(B, H, 7)
    a = model(batch["obs"], x, torch.full((B,), 5))
    b = model(batch["obs"], x, torch.full((B,), 90))
    assert not torch.allclose(a, b)


def test_loss_finite_and_trains_all_parameters():
    _, model, batch, sched = _setup()
    loss = model.compute_loss(batch, sched)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, f"parameters without gradient: {no_grad}"


def test_loss_is_masked_epsilon_mse():
    """compute_loss = MSE(predicted noise, true noise) over the valid steps only (rebuilt by hand)."""
    _, model, batch, sched = _setup()
    model.eval()
    batch["action_mask"][:, 10:] = 0
    x0 = batch["actions"]
    torch.manual_seed(1)
    loss = model.compute_loss(batch, sched)
    torch.manual_seed(1)                                   # same random draws, same order as compute_loss
    noise = torch.randn_like(x0)
    t = torch.randint(0, sched.num_train_steps, (B,))
    err = (model(batch["obs"], sched.add_noise(x0, noise, t), t) - noise).pow(2)
    assert torch.allclose(loss, err[:, :10].mean(), atol=1e-6)


def test_predict_action_chunk_shape_range_and_seed():
    _, model, batch, sched = _setup()
    model.eval()
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    a = model.predict_action_chunk(batch["obs"], sched, 10, generator=g1)
    b = model.predict_action_chunk(batch["obs"], sched, 10, generator=g2)
    assert a.shape == (B, H, 7)
    assert a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b)
