"""Tests of the v2 policy. They need no downloads: the encoders are replaced by random vectors."""
import importlib.util
import json
from contextlib import nullcontext

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ita_policy import SIZES, Policy, PolicyConfig  # noqa: E402
from ita_policy.agent import CLOSE, FINE, FINE_AT, LOOK, Agent, cut_out, part_to_do  # noqa: E402
from ita_policy.change import loose_camera, shift_and_zoom  # noqa: E402
from ita_policy.data import Demos, Order, long_waits, missing_turn, next_point, pack, valid_steps  # noqa: E402
from ita_policy.encoders import TEXT_WIDTH, VISION_WIDTH  # noqa: E402
from ita_policy.held_out import HELD_OUT, choose_words  # noqa: E402
from ita_policy.heads import miss  # noqa: E402
from ita_policy.learner import Learner  # noqa: E402
from ita_policy.model import BACK, look_back, point_rays  # noqa: E402

SMALL = dict(width=96, heads=4, enc_layers=2, dec_layers=2, dropout=0.0)


def fake(n=4, vision=1):
    torch.manual_seed(0)
    keep = torch.arange(9)[None] < torch.tensor([9, 5, 7, 3])[:n, None]
    o = dict(scene=torch.randn(n, 80, VISION_WIDTH * vision), wrist=torch.randn(n, 80, VISION_WIDTH * vision),
             scene_ray=torch.randn(n, 80, 6), wrist_ray=torch.randn(n, 80, 6), words=torch.randn(n, 9, TEXT_WIDTH),
             keep=keep, state=torch.randn(n, 10), past=torch.randn(n, len(BACK), 4), close=torch.randn(n, 80, VISION_WIDTH * vision),
             close_ray=torch.randn(n, 80, 6), fine=torch.randn(n, 80, VISION_WIDTH * vision), fine_ray=torch.randn(n, 80, 6))
    return o, torch.rand(n, 16, 7) * 2 - 1, torch.ones(n, 16, dtype=torch.bool), torch.randn(n, 2, 3)


def test_the_close_look_is_cut_out_where_the_hand_says():
    x = torch.arange(3 * 3 * 240 * 320).reshape(3, 3, 240, 320)
    y = cut_out(x, torch.tensor([LOOK, (88, 104), (120, 160)]))
    assert y.shape == (3, 3, *CLOSE)
    assert torch.equal(y[0], x[0, :, 48:168, 80:240]) and torch.equal(y[1], x[1, :, 88:208, 104:264]) and torch.equal(y[2], x[2, :, 120:, 160:])


def test_the_loose_camera_moves_only_a_little():
    rot = torch.linalg.qr(torch.randn(500, 3, 3))[0]
    pos, new = loose_camera(torch.zeros(500, 3), rot, torch.Generator().manual_seed(0))
    assert 0.004 < pos.std() < 0.006 and torch.allclose(new @ new.transpose(1, 2), torch.eye(3), atol=1e-5)
    angle = torch.arccos((((new @ rot.transpose(1, 2)).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1))
    assert 0.005 < angle.mean() < 0.025


def test_training_from_videos_is_like_training_from_pictures(tmp_path):
    pytest.importorskip("decord")
    pytest.importorskip("mujoco")
    from ita_sim.record import FORMAT, _write_video
    rng, demos = np.random.default_rng(0), []
    for d in range(2):
        f, n = tmp_path / "demos" / str(d), 23 + d
        f.mkdir(parents=True)
        for cam in ("scene", "wrist"):
            _write_video(f / f"{cam}.mp4", [np.full((240, 320, 3), 10 * t + 5 * d, np.uint8) for t in range(n)], 15)
        rows = {k: rng.normal(size=(n, *s)).astype(np.float32) for k, s in dict(hand_pos=(3,), hand_rot=(3, 3), grip=(), action=(7,), target_pos=(3,),
                dest_pos=(3,), wrist_cam_pos=(3,), wrist_cam_rot=(3, 3)).items()}
        meta = dict(seed=101 + d, steps=n, words=("cup", None, ""), command="pick up the cup", format=FORMAT, above=False)
        np.savez(f / "data.npz", **rows, executed=rows["action"], learn=np.ones(n), scene_cam_K=np.eye(3), scene_cam_pos=np.zeros(3),
                 scene_cam_rot=np.eye(3), wrist_cam_K=np.eye(3), meta=json.dumps(meta))
        demos.append(f)
    pack(demos, tmp_path / "a", 1)
    pack(demos, tmp_path / "b", 1, videos=True)
    assert not (tmp_path / "b" / "pictures.bin").exists()
    a, b = Demos([tmp_path / "a"] * 2, "all"), Demos([tmp_path / "a", tmp_path / "b"], "all")           # also both kinds together
    assert len(a) == len(b) == 2 * 47
    for i in (0, 22, 23, 46, 47, 60, 70, 93):
        x, y = a[i], b[i]
        assert np.array_equal(x["actions"], y["actions"]) and (x["scene"].int() - y["scene"].int()).abs().max() <= 2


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


def test_a_rare_turn_is_not_ignored():
    """One of ten equal pictures needs a turn: the absolute error answers "never", the square answers a little."""
    x = torch.zeros(10, 7)
    x[0, 5] = x[0, 0] = 6.0
    for turn, low, high in ((False, -0.1, 0.1), (True, 0.4, 0.8)):
        a = torch.zeros(7, requires_grad=True)
        opt = torch.optim.SGD([a], 0.1)
        for _ in range(800):
            opt.zero_grad()
            miss(a.expand(10, 7), x, turn).mean(0).sum().backward()
            opt.step()
        a = a.detach()
        assert low < float(a[5]) < high and abs(float(a[0])) < 0.15          # moving is learned as before


def test_the_angle_that_is_still_missing():
    def hand(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([1, -1, -1.0])            # it points down
    turn = missing_turn(np.stack([hand(a) for a in (0, 20, 50, 50, 50, 10, -30)]), np.array([0, 0, 0, 1, 1, 0, 0]) > 0, np.array([0] * 5 + [1] * 2))
    assert np.allclose(np.degrees(turn), [50, 30, 0, 0, 0, -40, 0], atol=1e-3)


def test_learning_to_turn_can_begin_with_an_older_model(tmp_path):
    o, actions, valid, points = fake()
    old = Policy(PolicyConfig(**SMALL, head="mixture", memory=True))
    torch.save(dict(policy=old.state_for_file()), tmp_path / "old.pt")
    x = Learner(PolicyConfig(**SMALL, head="mixture", memory=True, turn=True), tmp_path / "new", (torch.zeros(7), torch.ones(7)), Settings, "cpu", tmp_path / "old.pt")
    assert all(torch.equal(v, x.net.state_dict()[k]) and torch.equal(v, x.ema.state_dict()[k]) for k, v in old.state_dict().items())
    b = dict(actions=actions, valid=valid, points=points, turn=torch.tensor([0.0, 1.0, -0.5, 0.2]))
    first = [x.learn(o, b, nullcontext()), float(x.sums["angle"])][1]
    for _ in range(60):
        x.learn(o, b, nullcontext())
    assert float(x.net.losses(o, actions, valid, points, b["turn"])["angle"]) < 0.3 * first
    with pytest.raises(AssertionError):
        Learner(PolicyConfig(**SMALL, head="mixture"), tmp_path / "other", (torch.zeros(7), torch.ones(7)), Settings, "cpu", tmp_path / "old.pt")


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


def test_turns_far_away_are_left_out_and_begins_are_found(tmp_path):
    import json
    angle, turn = np.r_[np.zeros(6), 0, 15, 30, 45, 60, 60], np.r_[np.zeros(6), [0.6] * 4, 0, 0]          # waits 6 steps, turns by 60 degrees
    c, s, o = np.cos(np.radians(angle)), np.sin(np.radians(angle)), np.zeros(12)
    rot, act = np.stack([c, s, o, s, -c, o, o, o, o - 1], 1).reshape(12, 3, 3), np.full((12, 7), 0.1)
    act[:, 5], act[:, 6] = turn, np.r_[-np.ones(11), 1]
    N, metas = 24, [dict(seed=1, format=5, lesson="turn"), dict(seed=2, format=5)]
    (tmp_path / "pictures.bin").write_bytes(b"x")
    np.savez(tmp_path / "steps.npz", hand_rot=np.r_[rot, rot], action=np.r_[act, act], grip=np.zeros(N), learn=np.ones(N, bool), pushed=np.zeros(N, bool),
             start=np.zeros(2 * N + 1, int), first=np.array([0, 12, 24]), demo=np.repeat([0, 1], 12), metas=json.dumps(metas),
             **{k: np.zeros((N, 3)) for k in ("hand_pos", "target_pos", "dest_pos", "wrist_cam_pos")}, wrist_cam_rot=np.zeros((N, 3, 3)))
    d, only_near = Demos(tmp_path, "all"), Demos(tmp_path, "all", early_turns=0, turns=3)
    assert len(d) == 24 and d.turning.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert d.beginning.tolist() == [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16, 17, 18]
    assert only_near.different == 12 + 3 and only_near.steps[12:15].tolist() == [21, 22, 23]                # less than 20 degrees to go
    assert len(only_near) == 15 + 2 * 9 and max(only_near.turning) < 9
    both = Demos([tmp_path, tmp_path], "all", early_turns=2, turns=5, repeat=[1, 3])
    count = np.bincount(both.steps, minlength=48)
    assert count[:12].tolist() == [5] * 9 + [1] * 3 and count[12:24].tolist() == [2] * 9 + [1] * 3 and (count[24:] == count[:24] + 2).all()


def test_the_way_back_over_the_place_comes_more_often(tmp_path):
    """meta "fixes" counts the steps of the demo itself, also when long waits are left out."""
    N, metas = 24, [dict(seed=1, format=9, fixes=[[9, 11]]), dict(seed=2, format=9, fixes=[[1, 3], [8, 9]])]
    act, learn = np.full((N, 7), 0.1), np.ones(N, bool)
    act[:8], learn[12:13] = 0, False                                                                    # the first one waits 8 steps
    (tmp_path / "pictures.bin").write_bytes(b"x")
    np.savez(tmp_path / "steps.npz", hand_rot=np.tile(np.eye(3), (N, 1, 1)), action=act, grip=np.zeros(N), learn=learn, pushed=np.zeros(N, bool),
             start=np.zeros(2 * N + 1, int), first=np.array([0, 12, 24]), demo=np.repeat([0, 1], 12), metas=json.dumps(metas),
             **{k: np.zeros((N, 3)) for k in ("hand_pos", "target_pos", "dest_pos", "wrist_cam_pos")}, wrist_cam_rot=np.zeros((N, 3, 3)))
    d, often = Demos(tmp_path, "all"), Demos(tmp_path, "all", fixes=5)
    assert d.picture[d.steps[d.fixing]].tolist() == [9, 10, 13, 14, 20] and len(d) == N - 3 - 1
    count = np.bincount(often.picture[often.steps], minlength=N)
    assert (count[[9, 10, 13, 14, 20]] == 5).all() and count.sum() == len(d) + 5 * 4


def test_old_short_presses_can_be_left_out():
    from ita_policy.data import short_press
    assert short_press(dict(case="press", format=9)) and short_press(dict(case="button", format=7))
    assert not short_press(dict(case="press", format=10)) and not short_press(dict(case="rack", format=9)) and not short_press(dict(format=5))


def test_waiting_above_the_box_is_not_learned():
    from ita_policy.data import blind_wait
    assert blind_wait(dict(case="feed", format=10)) and not blind_wait(dict(case="feed", format=11)) and not blind_wait(dict(case="pack", format=7))


def test_questions_about_other_objects(tmp_path):
    """Three demos on tables with apple, egg and plate; one of them has saved the way of all objects."""
    import json
    N, steps, place = 60, 20, np.arange(9.0).reshape(3, 3)
    metas = [dict(seed=1, format=5, words=["apple", "plate", "on"], command="put the apple on the plate"),
             dict(seed=2, format=5, words=["egg", None, ""], command="take the egg"),
             dict(seed=3, format=5, words=["egg", "plate", "on"], command="put the egg on the plate", hold=8, objects=["egg", "plate", "apple"], pixels=[90, 90, 90])]
    for f, m in (("a", metas[:2]), ("b", metas[2:])):
        n = steps * len(m)
        (tmp_path / f).mkdir()
        (tmp_path / f / "pictures.bin").write_bytes(b"x")
        target, dest = (np.r_[np.tile(place[0], (20, 1)), np.tile(place[2], (20, 1))], np.r_[np.tile(place[1], (20, 1)), np.full((20, 3), np.nan)]) if f == "a" else (np.tile(place[0], (20, 1)), np.tile(place[1], (20, 1)))
        np.savez(tmp_path / f / "steps.npz", hand_rot=np.tile(np.eye(3), (n, 1, 1)), action=np.full((n, 7), 0.1), grip=np.zeros(n), learn=np.ones(n, bool), pushed=np.zeros(n, bool),
                 start=np.zeros(2 * n + 1, int), first=np.arange(0, n + 1, 20), demo=np.repeat(np.arange(len(m)), 20), metas=json.dumps(m), target_pos=target, dest_pos=dest,
                 hand_pos=np.zeros((n, 3)), wrist_cam_pos=np.zeros((n, 3)), wrist_cam_rot=np.zeros((n, 3, 3)),
                 **({} if f == "a" else dict(all_pos=np.stack([np.full((9, 3), 100.0 + t) for t in range(20)]))))
    rows = [dict(seed=1, ok=True, words=["apple", "plate", "egg"], at=place.tolist(), pixels=[90, 90, 90]),
            dict(seed=2, ok=True, words=["egg", "apple"], at=place[[2, 0]].tolist(), pixels=[90, 10]), dict(seed=2, ok=False)]
    (tmp_path / "o.jsonl").write_text("\n".join(map(json.dumps, rows)))
    d = Demos([tmp_path / "a", tmp_path / "b"], "all", objects=tmp_path / "o.jsonl")
    assert len(d) == N and d.z["finished"][:20].tolist() == [0] * 15 + [-1] + [1] * 4 and d.z["finished"][40:].tolist() == [0] * 12 + [-1] + [1] * 7
    asked = {}
    for i in range(3 * N):
        t = i % N
        text, p = d._ask(t, t, d.z["demo"][t])
        asked.setdefault(d.z["demo"][t], set()).add(text)
        if text == "take the egg" and t < 20:
            assert np.array_equal(p[0], place[2]) and np.isnan(p[1]).all()
        if text == "put the egg on the plate" and t < 20:
            assert np.array_equal(p, place[[2, 1]])
        if t >= 40:
            assert p[0, 0] == 100 + t - 40                                          # where it is at this step
    assert asked[0] == {"take the egg", "put the egg on the plate"}                 # never its own sentence
    assert asked[1] == {"take the egg"}                                             # nobody can see the apple, so only its own is left
    assert asked[2] == {"take the egg", "put the apple on the plate"}


def test_the_end_of_a_task_and_other_objects_can_be_learned(tmp_path):
    o, actions, valid, points = fake()
    x = Learner(PolicyConfig(**SMALL, head="mixture", memory=True, turn=True, finish=True), tmp_path, (torch.zeros(7), torch.ones(7)), Settings, "cpu")
    other = torch.randn_like(o["words"]), o["keep"], points.flip(0).clone()
    b = dict(actions=actions, valid=valid, points=points, turn=torch.zeros(4), finished=torch.tensor([1.0, 0, -1, 0]), ask_for=other)
    first = [x.learn(o, b, nullcontext()), {k: float(v) for k, v in x.sums.items()}][1]
    for _ in range(150):
        x.learn(o, b, nullcontext())
    now = x.net.losses(o, actions, valid, points, b["turn"], b["finished"], b["ask_for"])
    assert now["over"] < 0.3 * first["over"] and now["ask"] < 0.5 * first["ask"] and now["find"] < 0.5 * first["find"]
    over = x.net.eval().act(o, over=True)[2]
    assert over[0] > 0.5 > over[1] and len(x.net.act(o)) == 2


def test_object_and_place_are_read_apart(tmp_path):
    from ita_policy.encoders import Reader, take_apart
    assert take_apart("move the salt shaker next to the pepper shaker") == ("salt shaker", "next to", "pepper shaker")
    assert take_apart("place the egg beside the apple") == ("egg", "next to", "apple")
    assert take_apart("pick up the cup and put it on the plate") == ("cup", "on", "plate")
    assert take_apart("pick up the soap bottle") == ("soap bottle", "pick up", "") and take_apart("take the egg")[0] == "egg"
    text = "take the rusty gear off the line and put it in the red box"                         # more than one step: the whole sentence
    assert take_apart(text) == ("rusty gear", text, "red box") and take_apart("replace the battery") == ("battery", "replace the battery", "")
    if importlib.util.find_spec("mujoco"):
        from ita_policy.understand import all_instructions
        for r in all_instructions():
            assert take_apart(r["instruction"]) == (r["object"], r["task"], r["place"])

    r = Reader.__new__(Reader)                                         # without the big text model
    r.device, r.known, r.parts, read = "cpu", {}, {}, []
    r._read = lambda text: read.append(text) or torch.full((len(text.split()) + 1, TEXT_WIDTH), float(len(text)))
    words, keep = r(["put the egg next to the apple", "lift the apple"], apart=True)
    assert sorted(read) == ["next to", "pick up", "the apple", "the egg"] and words.shape == (2, 9, TEXT_WIDTH + 3)
    assert keep.sum(1).tolist() == [9, 6] and words[0, :, TEXT_WIDTH:].argmax(1).tolist() == [0] * 3 + [1] * 3 + [2] * 3
    assert r(["lift the apple"])[0].shape == (1, 4, TEXT_WIDTH)          # the whole sentence is still another thing

    o, actions, valid, points = fake()                                 # an older model can go on with it, and the marks count
    old = Learner(PolicyConfig(**SMALL), tmp_path / "old", (torch.zeros(7), torch.ones(7)), Settings, "cpu")
    torch.save(dict(policy=old.net.state_for_file()), tmp_path / "old.pt")
    x = Learner(PolicyConfig(**SMALL, apart=True), tmp_path / "new", (torch.zeros(7), torch.ones(7)), Settings, "cpu", tmp_path / "old.pt")
    mark = torch.nn.functional.one_hot(torch.arange(9) % 3, 3).float().expand(4, -1, -1)
    net = x.net.eval()
    a, b = (net.encode(dict(o, words=torch.cat([o["words"], m], -1)))[2] for m in (mark, mark.flip(-1)))
    assert not torch.allclose(a, b, atol=1e-5)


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
    more = Demos(folders, "all", turns=3)                                                         # turning examples come three times
    assert len(more) == 24 + 2 * len(d.turning) and set(more.steps[24:]) == set(d.steps[d.turning])
    assert torch.equal(more.action_scale()[0], d.action_scale()[0])
    alone = Demos(folders[1], "all")
    for i in (0, 5, 11):
        for k, v in alone[i].items():
            assert k == "command" or np.array_equal(np.asarray(v), np.asarray(d[12 + i][k]), equal_nan=True), k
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
    belt = np.zeros((20, 3))
    belt[:11, 1] = 0.08                                            # while a belt runs, the pictures change
    assert np.flatnonzero(long_waits(a, np.zeros(20, int), belt=belt)).tolist() == [11, 12]


def test_the_speed_of_the_belt_is_used():
    o = dict(fake()[0], belt=torch.zeros(4, 3))
    net = Policy(PolicyConfig(**SMALL, belt=True)).eval()
    fast = dict(o, belt=torch.full((4, 3), 0.1))
    assert not torch.allclose(net.act(o)[0], net.act(fast)[0])
    plain = Policy(PolicyConfig(**SMALL)).eval()
    assert torch.equal(plain.act(o)[0], plain.act(fast)[0])        # older models do not know about it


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


def test_the_fine_look_is_a_part_of_the_close_one_with_the_same_directions():
    """What a pixel of the cut shows must lie in the same direction as in the whole picture."""
    pytest.importorskip("mujoco")
    from ita_sim.arms import ARMS
    assert {tuple(a.look) for a in ARMS.values()} == set(FINE_AT)
    agent = Agent.__new__(Agent)
    policy = Policy(PolicyConfig(**SMALL, head="mixture", close=True, fine=True))
    agent.policy, agent.device, agent.close, agent.fine, agent.amp = policy, "cpu", True, True, nullcontext()
    agent.eyes = lambda x: x.float().mean(1).flatten(1)[:, :1].expand(-1, 80)[..., None]          # its first pixel
    agent.reader = lambda c, apart: (torch.zeros(len(c), 1, TEXT_WIDTH), torch.ones(len(c), 1, dtype=torch.bool))
    look = torch.tensor(list(FINE_AT))
    K = torch.tensor([[200.0, 0, 160], [0, 200, 120], [0, 0, 1]]).expand(2, 3, 3)
    where = torch.arange(240 * 320).reshape(240, 320).expand(2, 3, 240, 320)
    b = dict(scene=where, wrist=where, look=look, past=torch.zeros(2, len(BACK), 4), command=["a", "b"], hand_pos=torch.zeros(2, 3), hand_rot=torch.eye(3).expand(2, 3, 3), grip=torch.zeros(2),
             **{f"{c}_{k}": v for c in ("scene", "wrist") for k, v in dict(K=K, pos=torch.zeros(2, 3), rot=torch.eye(3).expand(2, 3, 3)).items()})
    o, _ = agent.prepare(b)
    for i, corner in enumerate(FINE_AT.values()):
        assert o["fine"][i, 0, 0] == corner[0] * 320 + corner[1]
        assert look[i][0] <= corner[0] and corner[0] + FINE[0] <= look[i][0] + CLOSE[0] and look[i][1] <= corner[1] and corner[1] + FINE[1] <= look[i][1] + CLOSE[1]
        row, col = corner[0] + FINE[0] / 16, corner[1] + FINE[1] / 20                                 # the middle of the first point
        d = torch.nn.functional.normalize(torch.tensor([(col - 160) / 200, -(row - 120) / 200, -1.0]), dim=0)
        assert torch.allclose(o["fine_ray"][i, 0, 3:], d, atol=1e-5)


def test_training_goes_on_with_a_fine_look(tmp_path):
    """It starts from a policy without it. The new look then counts like one more close look, and it is used."""
    c = PolicyConfig(**SMALL, head="mixture", close=True)
    old = Policy(c)
    torch.save(dict(policy=old.state_for_file()), tmp_path / "old.pt")
    a = type("A", (), dict(steps=10, lr=1e-3, decay=0.0, ema=0.9, seed=0))
    x = Learner(PolicyConfig(**SMALL, head="mixture", close=True, fine=True), tmp_path / "new", (torch.zeros(7), torch.ones(7)), a, "cpu", tmp_path / "old.pt")
    assert torch.equal(x.net.kind_fine, x.net.kind_close) and torch.equal(x.net.see[1].weight, old.see[1].weight)
    o, *_ = fake()
    p = x.ema.eval()
    assert not torch.allclose(p.act(o)[0], p.act(dict(o, fine=o["fine"] + 1))[0])


def test_the_next_point_is_where_the_fingers_move():
    z = [9, 5, 2, 2, 6, 9, 4, 3, 3, 8, 8, 9, 3, 7, 9, 9]                                         # one job, then a button, then only up
    pos = np.c_[np.arange(16), np.zeros(16), z].astype(np.float32) / 10
    shut = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1], bool)
    demo, learn = np.array([0] * 11 + [1] * 3 + [2] * 2), np.ones(16, bool)
    a = next_point(pos, shut, learn, demo)
    assert np.allclose(a[:3], pos[3]) and np.allclose(a[3:8], pos[8])                             # closes at 3, opens at 8
    assert np.isnan(a[8:11]).all() and np.allclose(a[11], pos[12]) and np.isnan(a[12:]).all()     # the button at 12
    learn[7:9] = False                                                                            # it lets go there by mistake
    a = next_point(pos, shut, learn, demo)
    assert np.allclose(a[:3], pos[3]) and np.isnan(a[3:8]).all()


def test_the_policy_learns_where_the_fingers_move_next():
    c = PolicyConfig(**SMALL, head="mixture", memory=True, close=True, fine=True, turn=True, finish=True, aim=True)
    net = Policy(c)
    o, actions, valid, points = fake()
    aim = torch.randn(4, 3) * 0.3
    aim[3] = float("nan")
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(500):
        loss = net.losses(o, actions, valid, points, torch.zeros(4), torch.tensor([1.0, 0, 0, 1]), aim=aim)
        opt.zero_grad(), loss["loss"].backward(), opt.step()
    found = net.eval().encode(o)
    assert loss["loss"].isfinite() and (found[5] - aim)[:3].abs().max() < 0.1 and ((found[4] > 0) == torch.tensor([True, False, False, True])).all()
