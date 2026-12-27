"""Tests of the v2 simulation. Those that need the downloaded rooms are skipped when they are missing."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from ita_sim import EnvConfig, HouseEnv, SceneError, assets, tasks  # noqa: E402
from ita_sim.expert import Expert, Stuck  # noqa: E402
from ita_sim.robot import HOME, Kinematics, rotmat, rotvec  # noqa: E402
from ita_sim.rooms import VISIBLE  # noqa: E402

try:
    ROOMS = assets.list_rooms("train") if assets.robot_xml().exists() else []
except FileNotFoundError:
    ROOMS = []
needs_assets = pytest.mark.skipif(not ROOMS, reason="rooms not downloaded")
needs_arms = pytest.mark.skipif(not ROOMS or not (assets.assets_dir() / "arms").exists(), reason="other arms not downloaded")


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


def test_new_objects_are_really_new():
    from ita_policy.encoders import take_apart
    old, new, rng = set(assets.KINDS), set(assets.NEW_KINDS), np.random.default_rng(0)
    assert not old & new and not set(assets.ROOM_WORDS) & set(assets.NEW_ROOM_WORDS)
    assert set(assets.NEW_ROOM_WORDS.values()) == new               # the same thing of the room is taken away
    seen = [tasks.new_words(rng, old) for _ in range(2000)]
    assert {a for a, _, _ in seen} == new - assets.TOO_THIN and {r for _, _, r in seen} == {"", "on", "in", "next to"}
    for a, b, rel in seen:
        assert (b is None) == (rel == "") and (b is None or b in old) and b not in assets.NEW_CLASH.get(a, ())
        assert rel != "in" or assets.NEW_KINDS[a].small
        text = tasks.command(rng, "place" if b else "pick", a, b, rel)
        assert take_apart(text) == (a, rel or "pick up", b or "")    # the policy can read the sentence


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
def test_teacher_lifts_a_new_object():
    env = HouseEnv(EnvConfig(images=False, max_extra=1))
    env.reset(5, room=ROOMS[0], words=("phone", None, ""))
    assert env.task.target.item in assets.new_items("phone")
    assert not any(p.word in assets.NEW_KINDS for p in env.scene.placed[1:])
    assert Expert(env).run()["success"]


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


@needs_assets
def test_plans_of_the_lessons():
    from types import SimpleNamespace

    from ita_sim import lessons
    can = {k.word for k in assets.KINDS.values() if k.grasp != "none"}
    env, seen = SimpleNamespace(words=set(assets.KINDS), can_pick=can, rooms=ROOMS), {}
    for seed in range(0, 1200, 2):
        p, q = lessons.plan(seed, env), lessons.plan(seed + 1, env)
        seen[p["lesson"]] = seen.get(p["lesson"], 0) + 1
        for x in (p, q):
            words = {w for w in (*x["words"][:2], *x["build"][:2], *x["extra"]) if w}
            assert lessons.possible(*x["words"], can) and not {"salt shaker", "pepper shaker"} <= words
            assert {w for w in x["words"][:2] if w} <= {w for w in (*x["build"][:2], *x["extra"]) if w}
        if p["lesson"] in ("swap", "twins"):                                       # one table, two sentences
            assert p["build"] == q["build"] and p["room"] == q["room"] and p["words"] != q["words"]
    assert set(seen) == set(lessons.SHARE) and all(abs(n / 600 - lessons.SHARE[k]) < 0.06 for k, n in seen.items())


@needs_assets
@pytest.mark.parametrize("lesson", ["swap", "twins", "crowded", "second", "lying"])
def test_teacher_does_every_lesson(lesson):
    from ita_sim import SceneError, lessons
    env, done = HouseEnv(EnvConfig(images=False)), 0
    for seed in range(7_200_000, 7_200_040, 2):
        p, table = lessons.plan(seed, env, lesson), []
        for s in (seed, seed + 1) if lesson in ("swap", "twins") else (seed,):
            p = lessons.plan(s, env, lesson)
            try:
                lessons.begin(env, s, p, tries=8)
            except SceneError:
                continue
            here = {o.word: o for o in env.scene.placed}
            table.append({w: env.scene.centre(o) for w, o in here.items()})
            assert env.task.target is here[p["words"][0]] and (env.task.dest is here[p["words"][1]] if p["words"][1] else True)
            assert p["words"][0] in env.task.command and set(p["extra"]) <= set(here)
            if lesson == "lying":
                assert env.scene.tilt(env.task.target) > 70
            if lesson == "crowded":
                assert len(here) >= 4
            r = Expert(env).run()
            done += r["success"] and not r["hits"]
        if len(table) == 2:
            assert all(np.allclose(table[0][w], table[1][w]) for w in table[0]) and set(table[0]) == set(table[1])
        if done >= 2:
            return
    raise AssertionError(f"{lesson}: the teacher did only {done}")


@needs_assets
def test_teacher_turns_the_hand_above_the_object(tmp_path):
    from ita_sim import lessons
    from ita_sim.record import folder, load_demo, make_demo, replay_demo
    env, seen = HouseEnv(EnvConfig()), dict(turned=0, arrived_wrong=0, arrived_straight=0)
    for seed in range(7_300_000, 7_300_030):
        row = make_demo(env, seed, tmp_path, 0.0, lesson="turn")
        assert row["words"] == lessons.plan(seed, env, "turn")["words"] and row["lesson"] == "turn"
        if not row["saved"]:
            continue
        d = load_demo(folder(tmp_path, seed), images=False)
        learn, turn = d["learn"] > 0, np.abs(d["action"][:, 5]) > 0.3
        gap = np.linalg.norm(d["hand_pos"][:, :2] - d["target_pos"][:, :2], axis=1)
        assert (gap[learn & turn & (np.cumsum(d["action"][:, 6] > 0) == 0)] < 0.08).all()              # never far away
        assert (d["learn"][np.argmax(learn):] > 0).all()                                               # only the way there is not learned
        seen["turned"] += (learn & turn).sum() >= 2
        seen["arrived_straight" if learn[0] else "arrived_wrong"] += 1
        if sum(seen.values()) < 5:
            ok, far = replay_demo(env, folder(tmp_path, seed))
            assert ok and far < 1e-4
        if min(seen.values()) >= 2:
            return
    raise AssertionError(seen)


@needs_assets
def test_teacher_takes_over_when_the_policy_goes_wrong(tmp_path):
    """A policy that takes the wrong object, one that closes on nothing and one that just waits."""
    from ita_sim.correct import correct_demo
    from ita_sim.record import check_demo, folder, load_demo, replay_demo
    env, reasons, replayed = HouseEnv(EnvConfig()), {}, 0
    for seed in range(7_400_000, 7_400_060):
        kind, plan = seed % 3, []

        def policy(obs, cameras):
            if kind == 0 and len(env.scene.placed) > 1:                    # goes for another object
                if not plan:
                    t = env.task
                    env.task = tasks.Task("pick", env.scene.placed[1], None, "", t.command)
                    plan.append(Expert(env)._grasp(env.scene.placed[1])[0])
                    env.task = t
                d = env.scene.to_base(plan[0]) - env.ctrl.pos
                close = np.linalg.norm(d) < 0.012 or env.ctrl.grip > 0.5
                move = np.array([0, 0, 0.6]) if close and env.arm.state().grip > 0.05 and env.ctrl.grip > 0.5 else np.clip(d / 0.035, -0.6, 0.6)
                return [np.r_[move, 0, 0, 0, 1.0 if close else -1.0]] * 2
            down = env.steps < 12
            return [np.array([0, 0, -0.3 if down else 0, 0, 0, 0, -1.0 if down or kind == 2 else 1.0])] * 8
        row = correct_demo(env, seed, tmp_path, policy)
        if not row["saved"]:
            continue
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        d = load_demo(folder(tmp_path, seed))
        k = row["taken_at"]
        assert check_demo(folder(tmp_path, seed)) == "" and not d["learn"][:k].any() and d["learn"][k:].all()
        assert d["scene"][0].std() < 3 < d["scene"][k].std() and np.isfinite(d["action"]).all()
        if replayed < 3:
            ok, far = replay_demo(HouseEnv(EnvConfig(images=False)), folder(tmp_path, seed))
            assert ok and far < 1e-4
            replayed += 1
        if sum(reasons.values()) >= 9 and len(reasons) >= 3:
            return
    raise AssertionError(reasons)


def dashboard():
    """The robot of the dashboard without its page and without a model."""
    import importlib.util
    from pathlib import Path
    pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("v2_app", Path(__file__).parents[1] / "scripts/v2_app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    robot = app.Robot(None, app.Board())
    robot.trained, robot.speed = set(ROOMS), 1000.0
    return app, robot


@needs_assets
def test_the_table_stays_between_two_instructions():
    app, robot = dashboard()
    teacher = []

    def think():                                                   # the teacher takes the place of the model
        if robot.env.steps == 0:
            teacher[:] = [Expert(robot.env).actions()]
        try:
            return [next(teacher[0])]                              # it looks before every movement
        except (Stuck, StopIteration):
            robot.stop.set()
            return [np.r_[np.zeros(6), -1.0]]
    robot.think = think
    for _ in range(5):                                             # not every random scene works for the teacher
        robot.stop.clear()
        assert robot.build(ROOMS[1], ("egg", "plate", "on"))
        made = robot.made
        robot.do_instruction("put the egg on the plate")
        if robot.board.state["result"] == "yes":
            robot.tidy()
            if not robot.why_not(("egg", None, "")):               # on the plate the camera may see too little of it
                break
    s = robot.env.scene
    egg, plate = robot.env.task.target, robot.env.task.dest
    robot.do_instruction("put the egg on the plate")               # nothing left to do
    assert robot.board.log[-1]["text"] == "It is already on the plate." and robot.made == made
    robot.do_instruction("give me the egg")
    assert robot.env.scene is s and robot.made == made and robot.env.task.target is egg      # the same table goes on
    assert robot.board.state["result"] == "yes" and s.touching(egg)
    robot.tidy()                                                   # puts it down again
    assert not s.touching(egg) and s.centre(egg)[2] < s.spot.height + 0.08 and s.tilt(plate) < 10
    before = {p.word: s.centre(p) for p in s.placed}
    robot.build = lambda *_: robot.env.close() or False            # no new scene possible: everything stays
    robot.board.set(rooms=[dict(id=ROOMS[5])])
    robot.do_room(ROOMS[5])
    now = robot.env.scene
    assert robot.room == ROOMS[1] and all(np.allclose(now.centre(p), before[p.word], atol=1e-3) for p in now.placed)
    robot.do_again()
    assert np.linalg.norm(now.centre(next(p for p in now.placed if p.word == "egg")) - before["egg"]) > 0.05


@needs_assets
def test_a_click_in_the_dashboard_shows_the_name():
    from ita_sim.scene import SCENE_CAM
    app, robot = dashboard()
    assert robot.build(ROOMS[0])
    s, (h, w) = robot.env.scene, app.SIZE
    seen = robot.env.render(SCENE_CAM).copy()
    robot.view, right = "top", 0
    robot.draw()
    for p in s.placed:
        x, y, _ = robot.on_picture(s.centre(p))
        robot.click = x / w, y / h
        robot.draw()
        right += robot.named is not None and robot.named[0].split(" (")[0] == p.word
    assert right >= len(s.placed) - 1                              # the arm may hide one
    robot.click = -1.0, 0.5
    robot.draw()
    assert robot.named is None                                     # a click beside the picture takes the name away
    # Nothing of this is in the picture of the model. Some graphics cards draw glass a little differently every time.
    assert np.abs(seen.astype(int) - robot.env.render(SCENE_CAM)).max() < 60


@needs_arms
@pytest.mark.parametrize("arm", ["ur5e", "crx5", "iiwa", "xarm7", "so101"])
def test_other_arms_move_like_the_franka(arm):
    """Every arm holds its hand straight down at the start, finds its way back to a pose, and has all motors."""
    from ita_sim.arms import ARMS
    kin = Kinematics(arm)
    pos, rot = kin.fk(kin.home)
    first = ARMS[arm].start or Kinematics().fk(Kinematics().home)[0]
    assert np.allclose(pos, first, atol=0.003) and -rot[2, kin.out_axis] * kin.out_sign > 0.999
    lo, hi = kin.limits.T
    assert (kin.home > lo).all() and (kin.home < hi).all() and len(kin.home) == len(ARMS[arm].joints)
    goal, turn = pos + [0.03, 0.05, -0.06], kin.top_down(np.arctan2(*rot[[1, 0], kin.close_axis]) + 0.4)
    q = kin.home
    for _ in range(40):
        q = kin.ik(q, goal, turn, 2)
    p, r = kin.fk(q)
    assert np.linalg.norm(p - goal) < 0.004 and np.linalg.norm(rotvec(turn @ r.T)) < 0.03


@needs_arms
@pytest.mark.parametrize("arm, seed, room", [("crx5", 730001, 2), ("so101", 730005, 302)])
def test_teacher_works_with_other_arms(arm, seed, room):
    env = HouseEnv(EnvConfig(images=False, arm=arm, wide=True))
    good = 0
    for k in range(3):
        try:
            env.reset(seed + 1000 * k, room=room, tries=8)
        except SceneError:
            continue
        good += Expert(env, rng=np.random.default_rng(k)).run()["success"]
    env.close()
    assert good >= 1
