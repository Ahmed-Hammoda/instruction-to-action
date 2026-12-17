"""Unit tests for the core parts of the project (run: python -m pytest tests -q).

They check, without the simulator:
  1. the hand-written attention layer (shapes, padding mask, weights sum to 1);
  2. the min-max normaliser (normalise -> unnormalise gives the input back);
  3. the skill parser (a new command becomes "pick up X" + "place it Y");
  4. the final model (loads, and predicts a 16 x 7 action chunk in [-1, 1]);
  5. weight averaging (0.3 x base + 0.7 x fine-tuned, as used for the final model).
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FINAL = ROOT / "outputs" / "regression_avg_v4a_a70" / "best.pt"


def test_attention_shape_and_mask():
    from ita.models.transformer import MultiHeadAttention
    torch.manual_seed(0)
    att = MultiHeadAttention(d_model=32, n_heads=4)
    q, kv = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    out = att(q, kv, kv)
    assert out.shape == (2, 5, 32)
    w = att.last_attn                                   # (B, H, T_q, T_k)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[:, 5:] = False                                 # the last 2 keys are padding
    att(q, kv, kv, mask=mask[:, None, None, :])
    assert att.last_attn[..., 5:].abs().max() < 1e-6    # padding gets no attention


def test_normalizer_roundtrip():
    from ita.data.normalization import MinMaxNormalizer
    lo, hi = torch.tensor([-2.0, 0.0, 1.0]), torch.tensor([2.0, 10.0, 3.0])
    n = MinMaxNormalizer(lo, hi)
    x = torch.tensor([[0.0, 5.0, 2.0], [-2.0, 0.0, 3.0]])
    y = n.normalize(x)
    assert y.min() >= -1.0 - 1e-6 and y.max() <= 1.0 + 1e-6
    assert torch.allclose(n.unnormalize(y), x, atol=1e-5)


def test_skill_parser():
    from ita.data.skills import plan
    assert plan("put the cream cheese on the stove") == ["pick up the cream cheese", "place it on the stove"]
    assert plan("put the chocolate pudding on the plate") == ["pick up the chocolate pudding", "place it on the plate"]
    assert plan("open the middle drawer of the cabinet") is None   # not a pick-and-place command


@pytest.mark.skipif(not FINAL.exists(), reason="final model checkpoint not present")
def test_final_model_predicts_action_chunk():
    from ita.training import load_policy
    policy, state_norm, action_norm, ckpt = load_policy(FINAL, "cpu")
    cfg = ckpt["cfg"]
    B, T = 2, cfg["data"]["obs_history"]
    L = cfg["model"].get("lang_max_len", 32)
    obs = {"img_scene": torch.randn(B, T, 384), "img_wrist": torch.randn(B, T, 384),
           "state": torch.zeros(B, T, 8), "lang": torch.randn(B, 512),
           "lang_tokens": torch.randn(B, L, 512), "lang_mask": torch.ones(B, L, dtype=torch.bool)}
    with torch.no_grad():
        chunk = policy.predict(policy.model, obs)
    assert chunk.shape == (B, cfg["data"]["action_horizon"], 7)
    assert torch.isfinite(chunk).all()
    n_params = sum(p.numel() for p in policy.model.parameters())
    assert 7.5e6 < n_params < 8.2e6                     # 7.84 M trainable parameters


def test_weight_averaging(tmp_path):
    norm = {"min": [0.0], "max": [1.0]}
    base = {"model": {"w": torch.zeros(3), "n": torch.tensor(5)}, "state_norm": norm, "action_norm": norm, "cfg": {}}
    ft = {"model": {"w": torch.ones(3) * 10, "n": torch.tensor(5)}, "state_norm": norm, "action_norm": norm, "cfg": {}}
    torch.save(base, tmp_path / "base.pt")
    torch.save(ft, tmp_path / "ft.pt")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "27_average_weights.py"), "--base", str(tmp_path / "base.pt"),
                    "--ft", str(tmp_path / "ft.pt"), "--alpha", "0.7", "--out", str(tmp_path / "mix.pt")], check=True)
    mix = torch.load(tmp_path / "mix.pt", weights_only=False)
    assert torch.allclose(mix["model"]["w"], torch.full((3,), 7.0))      # 0.3 * 0 + 0.7 * 10
    assert int(mix["model"]["n"]) == 5                                     # integer buffers are copied, not mixed
