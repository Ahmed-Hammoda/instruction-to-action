"""Tests of the v2 simulation. Those that need the downloaded rooms are skipped when they are missing."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from ita_sim import EnvConfig, HouseEnv, assets, tasks  # noqa: E402
from ita_sim.expert import Expert  # noqa: E402
from ita_sim.robot import HOME, Kinematics, rotmat, rotvec  # noqa: E402
from ita_sim.rooms import VISIBLE  # noqa: E402

try:
    ROOMS = assets.list_rooms("train") if assets.robot_xml().exists() else []
except FileNotFoundError:
    ROOMS = []
needs_assets = pytest.mark.skipif(not ROOMS, reason="rooms not downloaded")


def test_room_split_has_no_overlap():
    assert [assets.room_split(r) for r in (1, 20, 21, 25, 26, 30, 201, 226)] == \
        ["train", "train", "val", "val", "test", "test", "train", "test"]


def test_rotation_vector_round_trip():
    v = np.array([0.3, -0.7, 1.1])
    assert np.allclose(rotvec(rotmat(v)), v)
    assert np.allclose(rotmat(np.zeros(3)), np.eye(3))


def test_tasks_make_sense():
    rng = np.random.default_rng(0)
    can_pick = {k.word for k in assets.KINDS.values() if k.grasp != "none"}
    for _ in range(500):
        a, b, rel = tasks.sample_words(rng, "place", set(assets.KINDS), can_pick)
        assert a != b and assets.KINDS[a].grasp != "none"
        if rel == "in":
            assert assets.KINDS[b].holds == "in" and assets.KINDS[a].small
        if rel == "on":
            assert assets.KINDS[b].holds == "on"
        text = tasks.command(rng, "place", a, b, rel)
        assert a in text and b in text


def test_next_to_counts_only_when_the_right_object_was_moved():
    from types import SimpleNamespace as N

    class Scene:                                                     # two objects on a flat table, no physics
        spot, d = N(height=0.0), N(cvel=np.zeros((2, 6)))
        fallen = 0.0

        def __init__(self):
            self.at = {0: np.array([0.0, 0.0, 0.05]), 1: np.array([0.5, 0.0, 0.05])}

        def centre(self, p):
            return self.at[p.body]

        def z_range(self, p):
            return self.at[p.body][2] - 0.05, self.at[p.body][2] + 0.05

        def touching(self, a, b=None):
            return False

        def tilt(self, p):
            return self.fallen

    def task(dest="cup"):
        scene = Scene()
        a, b = (N(body=i, radius=0.04, item=N(word=w)) for i, w in enumerate(("mug", dest)))
        t = tasks.Task("place", a, b, "next to", "")
        t.begin(scene)
        return t, scene

    t, scene = task()
    assert not t.done(scene)
    scene.at[1] = np.array([0.12, 0.0, 0.05])                        # the cup was brought to the mug
    assert not t.done(scene)
    t, scene = task()
    scene.at[0] = np.array([0.38, 0.0, 0.05])                        # the mug was brought to the cup
    assert t.done(scene)
    scene.fallen = 80.0                                              # a cup that has fallen over is a failure
    assert not t.done(scene)
    t, scene = task("egg")                                           # an egg that has rolled is not
    scene.at[0], scene.fallen = np.array([0.38, 0.0, 0.05]), 80.0
    assert t.done(scene)


@needs_assets
def test_objects_do_not_cross_splits():
    train = {i.path for i in assets.items(split="train")}
    test = {i.path for i in assets.items(split="test")}
    assert train and test and not train & test


@needs_assets
def test_inverse_kinematics_reaches_the_pose():
    kin = Kinematics()
    p, _ = kin.fk(HOME)
    goal, rot, q = p + [0.1, 0.1, -0.15], kin.top_down(-np.pi / 2), HOME
    for _ in range(20):
        q = kin.ik(q, goal, rot)
    p, R = kin.fk(q)
    assert np.linalg.norm(p - goal) < 2e-3 and np.linalg.norm(rotvec(rot @ R.T)) < 0.02


@needs_assets
def test_objects_stand_on_something_visible():
    """Some rooms have physics shapes that cannot be seen; objects on them would seem to float."""
    env = HouseEnv(EnvConfig(split="train", images=False))
    for seed, room in enumerate([r for r in (3, 304, 220, 405) if r in ROOMS]):
        env.reset(seed, room=room)
        s, gid = env.scene, np.zeros(1, np.int32)
        cells = s.spot.cells[:: max(1, len(s.spot.cells) // 40)]
        for x, y in cells:
            start = np.array([x, y, s.spot.height + 0.5])
            seen = mujoco.mj_ray(s.m, s.d, start, np.array([0, 0, -1.0]), VISIBLE, 1, -1, gid)
            assert 0 <= seen < 0.515, f"nothing visible under the objects in room {room}"


@needs_assets
def test_same_seed_gives_same_scene_and_same_run():
    results = []
    for _ in range(2):
        env = HouseEnv(EnvConfig(rooms=(ROOMS[0],), image_size=(120, 160)))
        obs = env.reset(3)
        start = [env.scene.centre(p) for p in env.scene.placed]
        r = Expert(env).run()
        results.append((obs, start, r["steps"], env.arm.state().q))
        env.close()
    (o1, s1, n1, q1), (o2, s2, n2, q2) = results
    assert o1["command"] == o2["command"] and n1 == n2
    assert np.allclose(s1, s2) and np.allclose(q1, q2)
    assert np.abs(o1["scene"].astype(int) - o2["scene"]).mean() < 1


@needs_assets
def test_doing_nothing_does_not_succeed():
    env = HouseEnv(EnvConfig(rooms=(ROOMS[0],), images=False, max_steps=30))
    for skill in ("pick", "place"):
        env.reset(5, skill=skill)
        done = False
        while not done:
            obs, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
        assert not info["success"] and info["hits"] == 0
        assert set(obs) == {"command", "q", "hand_pos", "hand_rot", "grip", "path"}      # nothing from the simulator's truth
    env.close()


def test_training_mix_is_even():
    rng = np.random.default_rng(0)
    can_pick = {k.word for k in assets.KINDS.values() if k.grasp != "none"}
    seen = [tasks.balanced_words(rng, set(assets.KINDS), can_pick) for _ in range(2000)]
    for rel in ("", "on", "in", "next to"):
        assert 0.2 < np.mean([r == rel for *_, r in seen]) < 0.3
    assert all(a != b and (r != "in" or assets.KINDS[a].small) for a, b, r in seen)


@needs_assets
def test_teacher_misses_and_tries_again():
    env, good = HouseEnv(EnvConfig(rooms=(ROOMS[0],), images=False)), 0
    for seed in range(16):                                         # a miss that holds the object by chance is thrown away
        env.reset(seed, room=ROOMS[0])
        teacher, learn, closed, height = Expert(env, miss=1.0, rng=np.random.default_rng(seed)), [], [], []
        if teacher.run(lambda o, a, x: (learn.append(teacher.learn), closed.append(a[6] > 0), height.append(o["hand_pos"][2])))["success"]:
            good += 1
            learn, closed = np.array(learn), np.array(closed)
            assert (np.diff(closed.astype(int)) == 1).sum() == 2             # the fingers close twice
            assert (~learn).any() and learn[0] and learn[-1]
            assert closed[~learn][-5:].all() and not closed[~learn][0]       # not learned: going wrong and closing
            back = np.flatnonzero(~learn)[-1] + 1                            # learned: go up closed, open only there
            n = np.argmin(closed[back:])
            assert n > 1 and max(height[back:back + n + 6]) - height[back + n] < 0.025       # it is not going up any more
    assert good >= 5
    env.close()


@needs_assets
def test_the_hand_remembers_its_way():
    env = HouseEnv(EnvConfig(rooms=(ROOMS[0],), images=False))
    for _ in range(2):                                             # a new scene starts a new way
        seen = [env.reset(5)["hand_pos"]]
        for _ in range(70):
            obs, *_ = env.step([0, 0, 0.1, 0, 0, 0, 1])
            seen.append(obs["hand_pos"])
            assert len(env.observe()["path"]) == min(64, len(seen))              # looking twice changes nothing
            assert np.allclose(obs["path"][:, :3], seen[-64:]) and obs["path"][-1, 3] == obs["grip"]
    env.close()


@needs_assets
def test_teacher_notices_a_mistake_late():
    env, good, kinds = HouseEnv(EnvConfig(rooms=(ROOMS[0],), images=False)), 0, set()
    for seed in range(14):
        env.reset(seed, room=ROOMS[0])
        teacher, learn, closed = Expert(env, late=1.0, rng=np.random.default_rng(seed)), [], []
        if teacher.run(lambda o, a, x: (learn.append(teacher.learn), closed.append(a[6] > 0)))["success"]:
            good += 1
            kinds.add(teacher.late)
            learn, closed = np.array(learn), np.array(closed)
            back = np.flatnonzero(~learn)[-1] + 1
            assert closed[back:].any() and not closed[back:][:6].all() and learn[-1]       # open, go back, take it again
            assert (np.diff(closed.astype(int)) == 1).sum() == 2
    assert good >= 6 and kinds == {"empty", "drop"}
    env.close()


@needs_assets
def test_saved_demo_can_be_read_and_replayed(tmp_path):
    from ita_sim import record
    env = HouseEnv(EnvConfig(rooms=(ROOMS[0],)))
    for seed in range(100, 110):
        row = record.make_demo(env, seed, tmp_path, push_chance=1.0)
        if row["saved"]:
            break
    assert row["saved"]
    path = record.folder(tmp_path, seed)
    assert record.check_demo(path) == ""
    ok, difference = record.replay_demo(env, path)
    assert ok and difference < 1e-6
    (path / "wrist.mp4").write_bytes(b"broken")
    assert record.check_demo(path) != ""
    env.close()
