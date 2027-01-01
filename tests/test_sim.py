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
needs_places = pytest.mark.skipif(not ROOMS or not (assets.assets_dir() / "arms").exists() or not (assets.assets_dir() / "places").exists(),
                                 reason="models of the workplaces not downloaded")
needs_library = pytest.mark.skipif(not ROOMS or not (assets.assets_dir() / "objects/library/index.json").exists(), reason="object library not downloaded")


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


def test_all_kinds_together():
    from ita_policy.encoders import take_apart
    lists = [set(x) for x in (assets.KINDS, assets.NEW_KINDS, assets.WORK_KINDS, assets.FIXTURES, assets.LIB_KINDS, assets.PLACES)]
    assert len(set.union(*lists)) == sum(map(len, lists)) == len(assets.ALL_KINDS)      # every word means one kind
    named = {w for g in assets.ALIKE for w in g}
    assert named <= set(assets.ALL_KINDS) and set(assets.HIDDEN) <= set(assets.LIB_KINDS)
    assert all(m["author"] and "NC" not in m["licence"] for k in assets.LIBRARY.values() for m in k["models"])
    rng, left_out = np.random.default_rng(0), [("shoe", None, "")]
    seen = [tasks.many_words(rng, left_out) for _ in range(6000)]
    assert len({a for a, _, _ in seen}) > 110 and {r for _, _, r in seen} == {"", "on", "in", "next to"}
    for a, b, rel in seen:
        assert not {a, b} & set(assets.HIDDEN) and b not in assets.alike(a) and a != b and (b is None) == (rel == "")
        assert rel in ("", "next to") or assets.ALL_KINDS[b].holds == rel
    for a, b, rel in seen[:2000]:
        assert take_apart(tasks.command(rng, "place" if b else "pick", a, b, rel, many=True)) == (a, rel or "pick up", b or "")


@needs_library
def test_the_library_is_complete():
    for word in assets.LIB_KINDS:
        found = assets.lib_items(word)
        assert len(found) >= 3 and assets.lib_items(word, "train") and all(i.hold for i in found), word
        for i in found:
            assert i.size[:2].max() < 0.21 and i.size[2] < 0.18 and all(0 < h[4] * i.scale < 0.07 for h in i.hold)
        assert not {i.name for i in assets.lib_items(word, "train")} & {i.name for i in assets.lib_items(word, "test")}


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


def test_workplace_objects_are_complete():
    from ita_policy.encoders import take_apart
    from ita_sim import parts
    assert set(parts.MAKE) == set(assets.WORK_KINDS) and not set(assets.WORK_KINDS) & (set(assets.KINDS) | set(assets.NEW_KINDS))
    for word, kind in assets.WORK_KINDS.items():
        found = assets.work_items(word)
        assert len(found) == parts.MODELS and {i.split for i in found} == {"train", "test"}
        text = tasks.command(np.random.default_rng(0), "place", word, "tray", "on")
        assert take_apart(text) == (word, "on", "tray")
        for i in found:
            assert abs(i.lo[2]) < 1e-3 and (kind.grasp == "none" or i.size[:2].min() < 0.075)      # stands at height 0 and fits between the fingers
    m = assets.object_spec(assets.work_items("gear")[0]).compile()
    same = assets.object_spec(assets.work_items("gear")[0]).compile()
    assert np.array_equal(m.mesh_vert, same.mesh_vert) and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE


@needs_assets
def test_teacher_puts_a_workplace_object_on_the_tray():
    env = HouseEnv(EnvConfig(images=False, max_extra=1, object_split="train"))
    good = 0
    for seed in range(3):                                            # two of three are enough
        env.reset(seed, room=ROOMS[0], words=("battery", "tray", "on"))
        assert env.task.target.item.split == env.task.dest.item.split == "train"
        good += Expert(env).run()["success"]
    assert good >= 2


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
        assert set(obs) == {"command", "q", "hand_pos", "hand_rot", "grip", "path", "belt"}      # nothing from the simulator's truth
        assert not np.any(obs["belt"])                            # the speed that a belt reports; there is none here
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
@pytest.mark.parametrize("arm", ["franka", "ur5e", "crx5", "iiwa", "xarm7", "so101"])
def test_arm_stands_on_its_pillar(arm):
    """The lowest visible point of the arm is at the top of the pillar: no gap, and not sunk into it."""
    from ita_sim.arms import ARMS, robot_spec
    m = robot_spec(arm).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    low = np.inf
    for g in np.flatnonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_group <= 2)):
        if not m.body(m.geom_bodyid[g]).name.startswith("gripper/"):
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            low = min(low, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
    assert abs(low - ARMS[arm].foot) < 0.005


@needs_arms
@pytest.mark.parametrize("arm, seed, room, base", [("xarm7", 24, 405, "stand"), ("so101", 25, 212, "stand"), ("ur5e", 26, 212, "cabinet"),
                                                   ("iiwa", 27, 212, "frame"), ("crx5", 28, 212, "mobile")])
def test_base_changes_only_the_look(arm, seed, room, base):
    """The arm and the objects are where they are with the thin pillar, and the base touches nothing."""
    from ita_sim import bases
    from ita_sim.scene import Scene
    env = HouseEnv(EnvConfig(images=False, arm=arm, wide=True))
    for k in range(20):                                          # until the floor is free where the base would be
        env.reset(seed + 100 * k, room=room, skill="place")
        if bases.fits(env._maps[room], env.scene.spot, base, env.scene.spot.base[2] + env.kind.foot):
            break
    else:
        pytest.fail("no free floor for this base")
    thin, B = env.scene, mujoco.mjtObj.mjOBJ_BODY
    s = Scene(env._maps[room], thin.spot, thin.placed, arm=arm, base=base)
    own = [g for g in range(s.m.ngeom) if s.name(B, s.m.geom_bodyid[g]) == "robot_0/pedestal"]
    assert s.is_robot[own].all() and (s.m.geom_contype[own] != 0).any()
    assert not [1 for g, h, _ in s.contacts() if s.is_robot[g] != s.is_robot[h]]
    assert s.m.nq == thin.m.nq and s.m.nbody == thin.m.nbody + 1
    for i in range(thin.m.nbody):
        if thin.name(B, i):
            assert np.allclose(s.m.body(thin.name(B, i)).pos, thin.m.body_pos[i], atol=1e-6), thin.name(B, i)
    env.close()


@needs_arms
@pytest.mark.parametrize("arm, seed, room", [("crx5", 730001, 2), ("so101", 730005, 302)])
def test_teacher_works_with_other_arms(arm, seed, room):
    env = HouseEnv(EnvConfig(images=False, arm=arm, wide=True, stand=True))
    good = 0
    for k in range(3):
        try:
            env.reset(seed + 1000 * k, room=room, tries=8)
        except SceneError:
            continue
        good += Expert(env, rng=np.random.default_rng(k)).run()["success"]
    env.close()
    assert good >= 1


def test_workplaces_have_their_own_test_rooms():
    from ita_sim import places
    parts = {s: set(assets.list_rooms(s, "places")) for s in ("train", "val", "test")}
    assert [len(x) for x in parts.values()] == [220, 55, 55]
    assert len(set.union(*parts.values())) == 330 and set(places.BASE) == set(places.KINDS)


@needs_places
@pytest.mark.parametrize("kind", range(5, 16))
def test_teacher_works_in_every_workplace(kind):
    """The arm stands on the base of this place, or on the steel stand, and does its task."""
    from ita_sim import places
    arm = ("franka", "ur5e", "crx5", "iiwa", "xarm7", "so101")[kind % 6]
    env, good = HouseEnv(EnvConfig(images=False, arm=arm, wide=True, stand=True, where="places")), 0
    for k in range(4):
        try:
            env.reset(760000 + 10 * kind + k, room=100 * kind + 1 + k, tries=8)
        except SceneError:
            continue
        assert env.base in (places.BASE[kind], "stand")
        good += Expert(env, rng=np.random.default_rng(k)).run()["success"]
    env.close()
    assert good >= 2


@needs_places
def test_same_number_gives_the_same_workplace():
    from ita_sim import places
    a, b, c = (places.build(r).compile() for r in (604, 604, 605))
    assert a.ngeom == b.ngeom and np.array_equal(a.geom_pos, b.geom_pos) and np.array_equal(a.geom_rgba, b.geom_rgba)
    assert a.ngeom != c.ngeom or not np.array_equal(a.geom_pos, c.geom_pos)


@needs_places
@pytest.mark.parametrize("where, room", [("places", 803), ("houses", 212)])
def test_new_places_are_saved_and_replayed(tmp_path, where, room):
    from ita_sim.record import folder, make_demo, replay_demo
    env = HouseEnv(EnvConfig(arm="ur5e", wide=True, stand=True, where=where, rooms=(room,)))
    row = next(r for r in (make_demo(env, s, tmp_path) for s in range(770000, 770012)) if r["saved"])
    assert row["room"] == room and row["where"] == where and row["base"] == env.base
    other = HouseEnv(EnvConfig(images=False))                    # starts in the houses, with the arm and pillar of version 2
    ok, gap = replay_demo(other, folder(tmp_path, row["seed"]))
    assert ok and gap < 1e-6
    env.close(), other.close()


@needs_places
@pytest.mark.parametrize("case", ["pack", "sort", "fit", "battery", "valve", "button", "toolbox", "machine", "test", "kit", "rack", "stack", "feed"])
def test_teacher_does_every_real_case(case):
    """Within a few tries, and the same seed gives exactly the same run again."""
    env = HouseEnv(EnvConfig(images=False, wide=True, stand=True, where="places", arm="ur5e"))
    for seed in range(8_100_000, 8_100_006):
        ends = []
        for _ in range(2):
            env.reset_case(seed, case)
            assert not env.task.done(env.scene)
            r = Expert(env).run(actions=env.task.teach(Expert(env)))
            ends.append(env.scene.d.qpos.copy())
            if not r["success"]:
                break
        if r["success"]:
            assert np.allclose(*ends, atol=1e-9)
            break
    else:
        pytest.fail(f"the teacher never did {case}")
    env.close()


@needs_places
def test_belt_carries_the_parts_and_brings_them_back():
    env = HouseEnv(EnvConfig(images=False, wide=True, stand=True, where="places", arm="franka"))
    env.reset_case(8_100_010, "sort")
    s, t = env.scene, env.task
    p, before = t.row[len(t.row) // 2], [s.centre(q)[0] for q in t.row]
    for _ in range(45):
        env.step(np.r_[np.zeros(6), -1.0])
    moved = s.centre(p)[0] - before[len(t.row) // 2]
    assert 0.7 * t.fast * 3 < moved < 1.05 * t.fast * 3
    assert all(abs(s.centre(q)[0]) <= t.belt["turn"] + 0.05 for q in t.row)
    env.close()


@needs_places
@pytest.mark.parametrize("case, arm", [("pack", "ur5e"), ("machine", "franka")])
def test_a_real_case_is_saved_and_replayed(tmp_path, case, arm):
    from ita_policy.encoders import take_apart
    from ita_sim.record import check_demo, folder, load_demo, make_demo, replay_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, where="places", arm=arm))
    for seed in range(5200, 5208):
        row = make_demo(env, seed, tmp_path, 1.0, case=case, tries=3)
        if row["saved"]:
            break
    d = load_demo(folder(tmp_path, seed), images=False)
    assert row["case"] == case and row["relation"] == "case" and take_apart(row["command"]) and not check_demo(folder(tmp_path, seed))
    assert (np.linalg.norm(d["belt"], axis=1).max() > 0.02) == (case == "pack")        # the line says how fast its belt runs
    ok, far = replay_demo(HouseEnv(EnvConfig(images=False)), folder(tmp_path, seed))
    assert ok and far < 1e-4


@needs_library
def test_full_mix_of_the_generator():
    import sys
    sys.path.insert(0, "scripts")
    from v2_generate import FULL, SINGLE, recipe_full
    rows = [recipe_full(s, ("franka", "so101")) for s in range(4000)]
    assert abs(np.mean([r[1]["case"] for r in rows]) - FULL["case"]) < 0.03 and rows[0] == rows[1]
    assert abs(sum(SINGLE.values()) - 1) < 1e-9 and not any(recipe_full(s, ("franka",), SINGLE)[1]["case"] for s in range(500))
    assert all(r[2] == "places" and r[3] for r in rows if r[1]["case"]) and not any(r[1]["case"] and r[1]["lesson"] for r in rows)


@needs_places
@pytest.mark.parametrize("name", ["insert", "peg", "press", "turn", "stand"])
def test_teacher_does_every_skill_also_after_mistakes(name):
    from ita_sim import skills
    env = HouseEnv(EnvConfig(images=False, wide=True, stand=True, many=True, where="places", arm="ur5e"))
    good, repaired, places = 0, 0, set()
    for seed in range(8_200_000, 8_200_005):
        for wrong in (0, 1):
            env.reset_case(seed, name)
            assert not env.task.done(env.scene) and env.task.target.word not in skills.KEPT.get(name, ())
            ex = Expert(env, rng=np.random.default_rng(seed))
            ex.mistakes = wrong
            r = ex.run(actions=env.task.teach(ex))
            good, repaired = good + r["success"], repaired + bool(r["success"] and ex.repaired)
        if env.task.dest:
            places.add(env.task.dest.item.name)
            assert int(env.task.dest.item.name.rsplit("_", 1)[1]) % 2 == 0
    assert good >= (3 if name == "stand" else 8) and len(places) == (0 if name == "stand" else 5)
    assert repaired >= (0 if name == "stand" else 1)
    env.close()


@needs_places
@pytest.mark.parametrize("name", ["insert", "rack", "button"])
def test_a_repaired_mistake_is_saved_and_replayed(tmp_path, name):
    from ita_sim.record import check_demo, folder, load_demo, make_demo, replay_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, many=True, even=True, where="places", arm="franka"))
    for seed in range(5300, 5320):
        row = make_demo(env, seed, tmp_path, 0.0, case=name, tries=2, mistakes=1.0)
        if row["saved"] and row["repaired"]:
            break
    d = load_demo(folder(tmp_path, seed), images=False)
    assert row["repaired"] and 0 < d["learn"].mean() < 1 and d["learn"][-1] == 1 and not check_demo(folder(tmp_path, seed))
    ok, far = replay_demo(HouseEnv(EnvConfig(images=False)), folder(tmp_path, seed))
    assert ok and far < 1e-4


@needs_places
@pytest.mark.parametrize("name", ["insert", "rack", "press", "turn"])
def test_the_hand_arrives_beside_the_place_and_goes_sideways_first(tmp_path, name):
    """The wrong way there is not learned, the way sideways is; at its end the hand is at the same height and over the place."""
    from ita_sim.record import check_demo, folder, load_demo, make_demo, replay_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, many=True, even=True, where="places", arm="franka"))
    for seed in range(5400, 5420):
        row = make_demo(env, seed, tmp_path, 0.0, case=name, tries=2, beside=1.0)
        if row["saved"] and row["fixes"]:
            break
    d = load_demo(folder(tmp_path, seed), images=False)
    assert row["saved"] and row["fixes"] and not row["repaired"] and not check_demo(folder(tmp_path, seed))
    for a, b in row["fixes"]:
        way = d["hand_pos"][b] - d["hand_pos"][a]
        assert b > a and d["learn"][a:b].all() and not d["learn"][a - 1] and d["learn"][b:b + 3].all()
        assert 0.002 < np.linalg.norm(way[:2]) < 0.11 and (name in ("press", "turn") or abs(way[2]) < 0.012)
    ok, far = replay_demo(HouseEnv(EnvConfig(images=False, image_size=(96, 128))), folder(tmp_path, seed))
    assert ok and far < 1e-4


@needs_places
def test_a_button_is_held_and_a_missed_press_is_repeated(tmp_path):
    from ita_sim.record import folder, load_demo, make_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, many=True, even=True, where="places", arm="ur5e"))
    missed = 0
    for seed in range(5500, 5508):
        row = make_demo(env, seed, tmp_path, 0.0, case="press", tries=2, beside=1.0)
        if not row["saved"]:
            continue
        d = load_demo(folder(tmp_path, seed), images=False)
        z, act, low = d["hand_pos"][:, 2], d["action"], int(np.argmin(d["hand_pos"][:, 2]))
        still = np.flatnonzero((np.abs(act[:, :6]) < 1e-6).all(1) & d["learn"].astype(bool))
        assert sum(z[i] < z[low] + 0.02 for i in still) >= 2                     # it stays down there, and that is learned
        missed += not row["fixes"] and not d["learn"].all()
        assert d["learn"][low - 3:].all()
    assert missed
    env.close()


@needs_places
def test_the_policy_sees_how_a_lean_begins(tmp_path):
    """With beside the hand comes to the lying object straight (not learned); that it begins to lean there is learned."""
    from ita_sim.record import folder, load_demo, make_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, many=True, even=True, where="places", arm="ur5e"))
    seen = 0
    for seed in range(5600, 5606):
        row = make_demo(env, seed, tmp_path, 0.0, case="stand", tries=4, beside=1.0)
        if not row["saved"] or not row["fixes"]:
            continue
        d, (a, b) = load_demo(folder(tmp_path, seed), images=False), row["fixes"][0]
        lean = np.degrees(np.arccos(np.clip(np.abs(d["hand_rot"][:, 2]).max(1), 0, 1)))
        assert not d["learn"][:a].all() and d["learn"][a:b].all()
        assert lean[a] < 8 and lean[b - 1] > lean[a] + 10
        seen += 1
    assert seen >= 2
    env.close()


@needs_places
def test_the_arm_waits_above_the_belt_when_it_feeds_it(tmp_path):
    from ita_sim.record import folder, load_demo, make_demo
    env = HouseEnv(EnvConfig(image_size=(96, 128), wide=True, stand=True, many=True, even=True, where="places", arm="iiwa"))
    good = 0
    for seed in range(5700, 5704):
        row = make_demo(env, seed, tmp_path, 0.0, case="feed", tries=3, beside=1.0)
        if not row["saved"]:
            continue
        d, t, s = load_demo(folder(tmp_path, seed), images=False), env.task, env.scene
        still = (np.abs(d["action"][:, :6]) < 1e-6).all(1) & (d["action"][:, 6] > 0)
        long = [i for i in range(8, len(still)) if still[i - 8:i + 1].all()]          # longer than the fingers need to close
        y = np.array([(s.spot.base + s.R_base @ d["hand_pos"][i])[1] for i in long])
        assert (np.abs(y - t.belt["y"]) < 0.08).all()
        good += 1
    assert good >= 2
    env.close()


def test_skill_mix_of_the_generator():
    import sys
    sys.path.insert(0, "scripts")
    from v2_generate import BESIDE, SKILLS, recipe_skills
    rows = [recipe_skills(s, ("franka", "so101")) for s in range(4000)]
    assert abs(sum(BESIDE.values()) - 1) < 1e-9 and {recipe_skills(s, ("franka",), BESIDE)[1] for s in range(3000)} == set(BESIDE)
    assert abs(sum(SKILLS.values()) - 1) < 1e-9 and rows == [recipe_skills(s, ("franka", "so101")) for s in range(4000)]
    assert {n for a, n in rows if a == "franka"} == set(SKILLS) and not {"rack", "battery", "stand"} & {n for a, n in rows if a == "so101"}
