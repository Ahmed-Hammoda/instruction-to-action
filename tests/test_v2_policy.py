"""Tests of the v2 policy. They need no downloads: the encoders are replaced by random vectors."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ita_policy import SIZES, Policy, PolicyConfig  # noqa: E402
from ita_policy.data import valid_steps  # noqa: E402
from ita_policy.encoders import TEXT_WIDTH, VISION_WIDTH  # noqa: E402
from ita_policy.model import point_rays  # noqa: E402

SMALL = dict(width=96, heads=4, enc_layers=2, dec_layers=2, dropout=0.0)


def fake(n=4, vision=1):
    torch.manual_seed(0)
    keep = torch.arange(9)[None] < torch.tensor([9, 5, 7, 3])[:n, None]
    o = dict(scene=torch.randn(n, 80, VISION_WIDTH * vision), wrist=torch.randn(n, 80, VISION_WIDTH * vision),
             scene_ray=torch.randn(n, 80, 6), wrist_ray=torch.randn(n, 80, 6), words=torch.randn(n, 9, TEXT_WIDTH),
             keep=keep, state=torch.randn(n, 10))
    return o, torch.rand(n, 16, 7) * 2 - 1, torch.ones(n, 16, dtype=torch.bool), torch.randn(n, 2, 3)


def test_sizes():
    for name, low, high in (("20m", 19e6, 24e6), ("100m", 95e6, 110e6)):
        with torch.device("meta"):
            n = sum(p.numel() for p in Policy(PolicyConfig(**SIZES[name])).parameters())
        assert low < n < high, (name, n)


@pytest.mark.parametrize("head", ["regression", "flow", "mixture"])
def test_head_can_learn_four_examples(head):
    o, actions, valid, points = fake()
    net = Policy(PolicyConfig(**SMALL, head=head))
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for _ in range(500 if head == "flow" else 200):
        opt.zero_grad()
        net.losses(o, actions, valid, points)["loss"].backward()
        opt.step()
    a, found = net.eval().act(o)
    assert a.shape == (4, 16, 7) and found.shape == (4, 2, 3)
    assert (a - actions).abs().mean() < 0.15                       # 0.5 for a model that knows nothing


def test_padding_words_change_nothing():
    o, *_ = fake()
    net = Policy(PolicyConfig(**SMALL)).eval()
    a, _ = net.act(o)
    o["words"] = torch.where(o["keep"][..., None], o["words"], 99.0)
    b, _ = net.act(o)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("head", ["regression", "flow", "mixture"])
def test_steps_that_do_not_count_change_nothing(head):
    o, actions, valid, points = fake()
    points[1, 1] = float("nan")                                    # a pick has no destination
    valid[:, 9:] = False
    net = Policy(PolicyConfig(**SMALL, head=head)).eval()
    torch.manual_seed(1)
    a = net.losses(o, actions, valid, points)["loss"]
    actions = torch.where(valid[..., None], actions, 5.0)
    torch.manual_seed(1)
    b = net.losses(o, actions, valid, points)["loss"]
    assert a.isfinite() and torch.allclose(a, b)


def test_chunk_ends_at_a_push():
    pushed = np.zeros(30, bool)
    pushed[12:15] = True
    assert valid_steps(pushed, 8, 30, 16).tolist() == [True] * 5 + [False] * 11      # 8 to 12: decided before the push
    assert valid_steps(pushed, 15, 30, 16).tolist() == [True] * 15 + [False]         # the demo ends


def test_rays_point_at_what_the_camera_sees():
    K = torch.tensor([[[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]])
    turn = torch.tensor([[[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]]])   # the camera looks along +x, up is +z
    r = point_rays(K, torch.tensor([[1.0, 2, 3]]), turn)[0]
    assert torch.allclose(r[:, :3], torch.tensor([1.0, 2, 3])) and (r[:, 3] > 0.8).all()
    assert r[0, 5] > 0 > r[-1, 5]                                  # first row looks up, last row down
    assert r[0, 4] > 0 > r[9, 4]                                   # first column looks left (+y), last one right


def test_save_and_load(tmp_path):
    o, *_ = fake(vision=2)
    net = Policy(PolicyConfig(**SMALL, vision=("dinov2", "siglip2"), head="mixture")).eval()
    torch.save(dict(policy=net.state_for_file()), tmp_path / "x.pt")
    again = Policy.from_file(tmp_path / "x.pt")
    assert torch.equal(net.act(o)[0], again.act(o)[0])
