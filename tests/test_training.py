"""Checks for ita/training.py: the action-head switch, EMA and checkpoint round trip."""

import pytest
import torch

from ita.data.normalization import MinMaxNormalizer
from ita.training import EMA, POLICY_NAMES, build_policy, load_policy, save_checkpoint
from ita.utils import load_config

B, T_O, H = 3, 2, 16


def _batch():
    torch.manual_seed(0)
    obs = {"img_scene": torch.randn(B, T_O, 384), "img_wrist": torch.randn(B, T_O, 384),
           "state": torch.randn(B, T_O, 8), "lang": torch.randn(B, 512)}
    return {"obs": obs, "actions": torch.rand(B, H, 7) * 2 - 1, "action_mask": torch.ones(B, H)}


@pytest.mark.parametrize("name", POLICY_NAMES)
def test_every_policy_has_the_same_interface(name):
    pol = build_policy(name, load_config())
    batch = _batch()
    loss = pol.loss(pol.model, batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    pol.model.eval()
    a = pol.predict(pol.model, batch["obs"], generator=torch.Generator().manual_seed(0))
    assert a.shape == (B, H, 7) and a.abs().max() <= 1


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        build_policy("nope", load_config())


def test_ema_formula():
    lin = torch.nn.Linear(2, 2)
    ema = EMA(lin, decay=0.9)
    old = ema.model.weight.clone()
    with torch.no_grad():
        lin.weight.add_(1.0)
    ema.update(lin)                                    # step 1: d = min(0.9, 2/11)
    d = 2 / 11
    assert torch.allclose(ema.model.weight, d * old + (1 - d) * lin.weight)
    assert not ema.model.weight.requires_grad


def test_checkpoint_round_trip(tmp_path):
    cfg = load_config()
    pol = build_policy("diffusion", cfg)
    norm = MinMaxNormalizer([-1.0] * 7, [1.0] * 7)
    save_checkpoint(tmp_path / "x.pt", pol, pol.model, cfg, MinMaxNormalizer([0.0] * 8, [2.0] * 8), norm, epoch=3)
    pol2, s_norm, a_norm, ck = load_policy(tmp_path / "x.pt")
    assert pol2.name == "diffusion" and ck["epoch"] == 3
    assert torch.equal(s_norm.max, torch.full((8,), 2.0))
    for p, q in zip(pol.model.parameters(), pol2.model.parameters()):
        assert torch.equal(p, q)
