"""Tests of the v2 policy. They need no downloads: the encoders are replaced by random vectors."""
from contextlib import nullcontext

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ita_policy import SIZES, Policy, PolicyConfig  # noqa: E402
from ita_policy.agent import part_to_do  # noqa: E402
from ita_policy.change import shift_and_zoom  # noqa: E402
from ita_policy.data import Demos, Order, long_waits, valid_steps  # noqa: E402
from ita_policy.encoders import TEXT_WIDTH, VISION_WIDTH  # noqa: E402
from ita_policy.held_out import HELD_OUT, choose_words  # noqa: E402
from ita_policy.learner import Learner  # noqa: E402
from ita_policy.model import BACK, look_back, point_rays  # noqa: E402

SMALL = dict(width=96, heads=4, enc_layers=2, dec_layers=2, dropout=0.0)


def fake(n=4, vision=1):
    torch.manual_seed(0)
    keep = torch.arange(9)[None] < torch.tensor([9, 5, 7, 3])[:n, None]
    o = dict(scene=torch.randn(n, 80, VISION_WIDTH * vision), wrist=torch.randn(n, 80, VISION_WIDTH * vision),
             scene_ray=torch.randn(n, 80, 6), wrist_ray=torch.randn(n, 80, 6), words=torch.randn(n, 9, TEXT_WIDTH),
             keep=keep, state=torch.randn(n, 10), past=torch.randn(n, len(BACK), 4), close=torch.randn(n, 80, VISION_WIDTH * vision),
             close_ray=torch.randn(n, 80, 6))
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


@pytest.mark.parametrize("extra", [dict(memory=True), dict(close=True), dict(memory=True, close=True)])
def test_memory_and_close_look(extra, tmp_path):
    o, actions, valid, points = fake()
    for k in ("scene", "wrist", "close", "state", "words", "past"):                # four examples that look the same,
        o[k] = o[k][:1].expand_as(o[k]).clone()
    o["keep"][:] = True
    for k in ("past",) * extra.get("memory", False) or ("close",):                 # except for the new part
        o[k] = torch.randn_like(o[k])
    net = Policy(PolicyConfig(**SMALL, **extra, forget=0.0))
    for k in ("scene_ray", "wrist_ray", "close_ray"):
        o[k] = o[k][:1].expand_as(o[k])
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for _ in range(300):
        opt.zero_grad()
        net.losses(o, actions, valid, points)["loss"].backward()
        opt.step()
    a, _ = net.eval().act(o)
    assert (a - actions).abs().mean() < 0.15
    torch.save(dict(policy=net.state_for_file()), tmp_path / "x.pt")
    assert torch.equal(a, Policy.from_file(tmp_path / "x.pt").act(o)[0])


def test_memory_can_be_hidden():
    o, *_ = fake()
    net = Policy(PolicyConfig(**SMALL, memory=True, forget=1.0)).train()
    a = net.encode(o)[2]
    o["past"] = torch.randn_like(o["past"])
    assert torch.equal(a, net.encode(o)[2]) and not torch.equal(net.eval().encode(o)[2], a)


def test_look_back_is_the_same_in_training_and_on_the_robot():
    whole = np.arange(400.0).reshape(100, 4)
    for t in (0, 3, 30, 90):
        assert np.array_equal(look_back(whole, t), look_back(whole[:t + 1][-64:], min(t, 63)))
    assert np.array_equal(look_back(whole, 53, 50)[:, 0], whole[[50] * 6, 0])     # never into the demo before


def test_two_packed_folders_are_like_one(tmp_path):
    import io
    import json

    from PIL import Image
    rng, folders = np.random.default_rng(0), []
    for f, metas in enumerate(([(1, 3, False), (2, 3, True)], [(3, 4, True)])):    # seed, format, miss
        folders.append(tmp_path / str(f))
        folders[-1].mkdir()
        n = [12] * len(metas)
        jpg = []
        for seed, *_ in metas:
            for t in range(12):
                for c in range(2):
                    b = io.BytesIO()
                    Image.new("RGB", (32, 24), (60 * seed, 10 * t, 200 * c)).save(b, "JPEG", quality=95)
                    jpg.append(b.getvalue())
        (folders[-1] / "pictures.bin").write_bytes(b"".join(jpg))
        N = sum(n)
        rows = dict(hand_pos=rng.random((N, 3)), hand_rot=rng.random((N, 3, 3)), grip=rng.random(N), action=rng.random((N, 7)) + 0.1,
                    target_pos=rng.random((N, 3)), dest_pos=rng.random((N, 3)), wrist_cam_pos=rng.random((N, 3)), wrist_cam_rot=rng.random((N, 3, 3)))
        cams = {k: rng.random((len(n), 3, 3)) for k in ("scene_cam_K", "scene_cam_rot", "wrist_cam_K")}
        np.savez(folders[-1] / "steps.npz", **rows, **cams, scene_cam_pos=rng.random((len(n), 3)), learn=np.ones(N, bool), pushed=np.zeros(N, bool),
                 start=np.r_[0, np.cumsum([len(j) for j in jpg])], first=np.r_[0, np.cumsum(n)], demo=np.repeat(np.arange(len(n)), n),
                 metas=json.dumps([dict(seed=s, format=v, miss=m, words=["egg", "", ""], command=str(s), steps=12) for s, v, m in metas]))
    d = Demos(folders, "all")
    assert len(d) == 24 and [d[i]["command"] for i in (0, 11, 12, 23)] == ["1", "1", "3", "3"]      # the old miss is left out
    alone = Demos(folders[1], "all")
    for i in (0, 5, 11):
        for k, v in alone[i].items():
            assert k == "command" or np.array_equal(np.asarray(v), np.asarray(d[12 + i][k])), k
        assert abs(int(d[12 + i]["scene"][1].float().mean()) - 10 * i) < 4 and d[12 + i]["wrist"][2].float().mean() > 190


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
    learn = np.ones(30, bool)
    assert valid_steps(pushed, learn, 8, 30, 16).tolist() == [True] * 5 + [False] * 11      # 8 to 12: decided before the push
    assert valid_steps(pushed, learn, 15, 30, 16).tolist() == [True] * 15 + [False]  # the demo ends
    learn[20:25] = False                                                             # a miss on purpose
    assert valid_steps(pushed, learn, 15, 30, 16).tolist() == [True] * 5 + [False] * 11


def test_only_the_end_of_a_long_wait_is_left_out():
    a = np.zeros((20, 7))
    a[:, 6] = -1
    a[:4, 0] = 1                                                   # moves, then waits 9 steps with closed fingers
    a[4:13, 6] = 1
    a[13:, 2], a[13:, 6] = 1, 1
    assert np.flatnonzero(long_waits(a, np.zeros(20, int))).tolist() == [9, 10, 11, 12]
    two = np.repeat([0, 1], 10)                                    # a new demo starts a new wait
    assert np.flatnonzero(long_waits(a, two)).tolist() == [9]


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


def test_a_plan_that_starts_with_waiting_is_done_completely():
    plan = np.zeros((16, 7))
    plan[:, 6], plan[8:, 2] = 1, 0.6                               # wait 8 steps with closed fingers, then lift
    assert len(part_to_do(plan)) == 16
    plan[0, 6] = -1                                                # closing the fingers is not waiting
    assert len(part_to_do(plan)) == 8
    plan[:, 2] = 0.6
    assert len(part_to_do(plan)) == 8


class Settings:
    steps, lr, decay, ema, seed = 40, 1e-3, 0.05, 0.999, 0


def train(folder, heads, steps, start=0):
    """Learners trained side by side on the same batches."""
    scale = torch.zeros(7), torch.ones(7)
    ls = [Learner(PolicyConfig(**{**SMALL, "dropout": 0.1}, head=h), folder / h, scale, Settings, "cpu") for h in heads]
    for step in range(start, steps):
        g = torch.Generator().manual_seed(step)
        o, *_ = fake()
        o = {k: v + 0.1 * torch.randn(v.shape, generator=g) if v.is_floating_point() else v for k, v in o.items()}
        b = dict(actions=torch.rand(4, 16, 7, generator=g) * 2 - 1, valid=torch.ones(4, 16, dtype=torch.bool), points=torch.randn(4, 2, 3, generator=g))
        for x in ls:
            x.learn(o, b, nullcontext())
    return ls


def same(a, b):
    pairs = [(a.net.state_dict(), b.net.state_dict()), (a.ema.state_dict(), b.ema.state_dict())]
    return all(torch.equal(x[k], y[k]) for x, y in pairs for k in x)


def test_side_by_side_gives_exactly_the_same_models_as_alone(tmp_path):
    together = train(tmp_path / "both", ["regression", "mixture", "flow"], 12)
    for x in together:
        alone, = train(tmp_path / "alone", [x.net.c.head], 12)
        assert same(x, alone)
    memory = [{p.data_ptr() for n in (x.net, x.ema) for p in n.parameters()} for x in together]
    assert not memory[0] & memory[1] and not memory[1] & memory[2]             # no weight is stored in common


def test_a_stopped_training_goes_on_as_if_nothing_had_happened(tmp_path):
    whole = train(tmp_path / "whole", ["regression", "mixture"], 12)
    for x in train(tmp_path / "parts", ["regression", "mixture"], 7):
        x.save()
    again = train(tmp_path / "parts", ["regression", "mixture"], 12, start=7)
    assert [x.step for x in again] == [12, 12] and all(same(x, y) for x, y in zip(whole, again))


def test_a_damaged_save_is_replaced_by_the_one_before(tmp_path):
    x, = train(tmp_path, ["regression"], 3)
    x.save()
    x.learn(fake()[0], dict(zip(("actions", "valid", "points"), fake()[1:])), nullcontext())
    x.save()
    (tmp_path / "regression" / "last.pt").write_bytes(b"half a file")
    y, = train(tmp_path, ["regression"], 0)
    assert y.step == 3


def test_order_continues_where_it_stopped():
    whole = list(Order(50, 8, 3, 0, 20))
    assert whole[9:] == list(Order(50, 8, 3, 9, 20)) and len(whole) == 20
    assert len({i for b in whole[:6] for i in b}) == 48 and whole[0] != whole[6]


def test_shift_and_zoom_moves_the_lens_numbers_with_the_picture():
    K = torch.tensor([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]).expand(32, 3, 3)
    x = torch.zeros(32, 3, 240, 320)
    x[:, :, 100:106, 200:206] = 255                                # a bright spot, seen in one fixed direction
    ray = lambda K, u, v: torch.stack([(u - K[:, 0, 2]) / K[:, 0, 0], (v - K[:, 1, 2]) / K[:, 1, 1]], -1)  # noqa: E731
    y, L = shift_and_zoom(x, K, torch.Generator().manual_seed(0), zoom=0.2, shift=0.1)
    w = y[:, 0] / y[:, 0].sum((1, 2), keepdim=True)
    u, v = (w.sum(1) * (torch.arange(320) + 0.5)).sum(1), (w.sum(2) * (torch.arange(240) + 0.5)).sum(1)
    assert (u - 203).abs().max() > 15                              # it really moved
    assert torch.allclose(ray(L, u, v), ray(K, torch.tensor(203.0), torch.tensor(103.0)), atol=2e-3)


def test_left_out_combinations():
    from ita_sim.assets import KINDS
    assert len(set(HELD_OUT)) == 30 and {c[2] for c in HELD_OUT} == {"in", "on", "next to"}
    assert all(a in KINDS and b in KINDS and a != b for a, b, _ in HELD_OUT)
    rng, words = np.random.default_rng(0), set(KINDS)
    can = words - {"plate"}
    known = [choose_words(rng, words, can, "known") for _ in range(2000)]
    assert not set(known) & set(HELD_OUT) and {k[2] for k in known} == {"", "in", "on", "next to"}
    assert {k[0] for k in known if k[2]} == can                    # every object is still carried somewhere
    assert {choose_words(rng, words, can, "new") for _ in range(2000)} == set(HELD_OUT)
