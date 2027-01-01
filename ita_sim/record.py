"""Record one demonstration and read it back.

One folder per demonstration:
    scene.mp4, wrist.mp4   what the two cameras saw before every action
    data.npz               one row per action, everything in the robot base frame, plus the command
"""
import json
import os
import shutil
from pathlib import Path

import imageio
import numpy as np

from ita_sim import lessons, tasks
from ita_sim.env import HouseEnv, SceneError
from ita_sim.expert import Expert
from ita_sim.robot import CONTROL_DT
from ita_sim.scene import WRIST_CAM

FORMAT = 11                   # 3: learn (False for steps that are wrong on purpose), misses, shorter waits
                              # 4: after a miss the fingers stay closed until the hand is up again
                              # 5: some have a lesson, see lessons.py. Later also with the way of all objects
                              # 6: with the name of the arm; new objects, wide (EnvConfig.wide)
                              # 7: all kinds of objects (EnvConfig.many), real cases (cases.py), the speed of the belt, more than one try
                              # 8: general skills (skills.py), mistakes on purpose in jobs, rare colours more often (even)
                              # 9: the hand arrives beside the place and goes sideways first (beside); fixes: the steps in which it does
                              # 10: with beside a button is pressed on and held for a moment, and some are missed first; other ways to stand things up
                              # 11: what lies is reached with a straight hand that then leans; feed waits above the belt, not above the box


MOST = 9                      # objects of which the way is saved


def on_table(env) -> dict:
    """For the meta data: the words of all objects in the order of all_pos, and how many pixels of the fixed camera show them."""
    s = env.scene
    return dict(objects=[p.word for p in s.placed[:MOST]], pixels=env._count_pixels(s.placed[:MOST]))


def folder(root, seed: int) -> Path:
    return Path(root) / f"{seed // 1000:06d}" / f"{seed:09d}"


class Push:
    """Now and then pushes the hand off its path while it moves freely.

    The saved action stays the correct one, so the data shows how to come back from a mistake.
    """

    def __init__(self, rng, chance: float):
        self.rng = rng
        self.left = int(rng.integers(1, 3)) if rng.random() < chance else 0     # how many pushes
        self.steps, self.offset, self.count = 0, np.zeros(7), 0

    def __call__(self, action, free: bool):
        if not free:
            self.steps = 0
        elif not self.steps and self.left and self.rng.random() < 0.12:
            v, w = self.rng.normal(size=3), self.rng.normal(size=3)
            self.offset = np.r_[v / np.linalg.norm(v) * self.rng.uniform(0.5, 1.0),
                                w / np.linalg.norm(w) * self.rng.uniform(0, 0.4), 0]
            self.steps, self.left, self.count = int(self.rng.integers(3, 6)), self.left - 1, self.count + 1
        if self.steps:
            self.steps -= 1
            action = np.clip(action + self.offset, -1, 1)
        return np.asarray(action, np.float32)                # exactly what is saved, so a replay is exact


def _write_video(path, frames, fps):
    imageio.mimsave(path, frames, fps=fps, codec="libx264", macro_block_size=16,
                    ffmpeg_log_level="error", output_params=["-crf", "20", "-g", "10", "-threads", "1"], quality=None)


def make_demo(env: HouseEnv, seed: int, root, push_chance: float = 0.4, miss_chance: float = 0.0,
              late_chance: float = 0.0, lesson: bool | str = False, without=(), new: bool = False, above: bool = False, case: bool | str = False, tries: int = 1, mistakes: float = 0.0, beside: float = 0.0) -> dict:
    """Play one seed and save it if it is clean. Returns one line for the list of all seeds.
    lesson: a scene of lessons.py, True for the usual mix or the name of one lesson. without: tasks (object, place, relation) that are not wanted.
    new: the wanted object is one of assets.NEW_KINDS. above: the hand turns only above the object.
    case: a scene of cases.py, True for the usual mix or the name of one. tries: so often the teacher may begin again in the
    same scene, each time with another way to hold things. mistakes: share of the cases with one or two mistakes on purpose that are repaired.
    beside: in cases, chance at every place that the hand first arrives a little beside it."""
    rng = np.random.default_rng([seed, 1])                   # apart from the scene's own random numbers
    todo = lessons.plan(seed, env, lesson if isinstance(lesson, str) else "") if lesson else None
    if case:
        return _make_case(env, seed, root, push_chance, case if isinstance(case, str) else "", tries, mistakes, beside)
    words = tuple(todo["words"]) if lesson else tasks.many_words(rng, without) if env.cfg.many else tasks.new_words(rng, env.words) if new else tasks.balanced_words(rng, env.words, env.can_pick)
    speed = float(rng.uniform(0.7, 1.0))
    room = int(rng.choice(env.rooms))                        # fixed, or rooms with large tables would win
    if lesson:
        room = todo["room"]
    row = dict(seed=seed, words=words, speed=round(speed, 3), room=room, saved=False, arm=env.cfg.arm, look=env.kind.look, wide=env.cfg.wide, stand=env.cfg.stand, where=env.cfg.where, new=new, above=above or lesson == "turn", **(dict(lesson=todo["lesson"]) if lesson else {}))
    if words in without:
        return dict(row, why="kept for tests")
    row["many"] = env.cfg.many
    for way in range(tries):
        try:
            lessons.begin(env, seed, todo) if lesson else env.reset(seed, room=room, words=words)
        except SceneError:
            return dict(row, why="no scene")
        t, push, log = env.task, Push(rng, push_chance), []
        row.update(on_table(env), base=env.base, way=way)
        expert = Expert(env, speed, miss_chance, np.random.default_rng([seed, 2] + [way] * (way > 0)), late_chance, row["above"], way)
        r = expert.run(lambda obs, action, executed: log.append(one_step(env, obs, action, executed, expert.learn)), push)
        if r["success"] and not r["hits"]:
            break
    row.update(command=t.command, skill=t.skill, relation=t.relation, target=t.target.item.name,
               dest=t.dest.item.name if t.dest else "", steps=len(log), pushes=push.count, miss=expert.miss,
               late=expert.late, hits=int(r["hits"]))
    if not r["success"] or r["hits"]:
        return dict(row, why=r["why"] or "touched " + "/".join(sorted({h.split("_")[0] for h in env.hits})))
    return save_demo(env, seed, root, row, log)


def _make_case(env: HouseEnv, seed: int, root, push_chance, name, tries, mistakes=0.0, beside=0.0) -> dict:
    rng = np.random.default_rng([seed, 1])
    speed = float(rng.uniform(0.8, 1.0))
    row = dict(seed=seed, case=name, case_asked=name, words=("", None, "case"), speed=round(speed, 3), room=0, saved=False, arm=env.cfg.arm, look=env.kind.look, wide=env.cfg.wide,
               stand=env.cfg.stand, where=env.cfg.where, many=env.cfg.many, even=env.cfg.even, new=False, above=False, pushes=0, miss=False, late="")
    for way in range(tries):
        try:
            env.reset_case(seed, name)
        except SceneError:
            return dict(row, why="no scene")
        t, push, log = env.task, Push(rng, push_chance), []
        row.update(on_table(env), base=env.base, way=way, case=t.name, room=env.scene.room, words=(t.target.word, t.dest.word if t.dest else None, "case"),
                   command=t.command, skill="case", relation="case", target=t.target.item.name, dest=t.dest.item.name if t.dest else "", limit=t.limit)
        expert = Expert(env, speed, rng=np.random.default_rng([seed, 2, way]), way=way)
        expert.mistakes = int(expert.rng.choice([1, 2], p=[0.65, 0.35])) if expert.rng.random() < mistakes else 0
        expert.beside = beside
        r = expert.run(lambda obs, action, executed: log.append(one_step(env, obs, action, executed, expert.learn)), push, t.teach(expert))
        row.update(steps=len(log), pushes=push.count, slips=len(expert.wrong), repaired=expert.repaired, fixes=expert.fixes, hits=int(r["hits"]))
        if r["success"] and not r["hits"]:
            break
    else:
        return dict(row, why=r["why"] or "touched " + "/".join(sorted({h.split("_")[0] for h in env.hits})))
    for a, b in expert.wrong:                                # an object slipped: only the way back is meant to be learned
        for x in log[a:b]:
            x["learn"] = np.float32(0)
    return save_demo(env, seed, root, row, log)


def one_step(env, obs, action, executed, learn) -> dict:
    """Everything that is saved of one step. Must be called before the action is carried out."""
    s, t, i = env.scene, env.task, env.scene.m.camera(WRIST_CAM).id
    everything = np.full((MOST, 3), np.nan)
    for k, p in enumerate(s.placed[:MOST]):
        everything[k] = s.to_base(s.centre(p))
    return dict(
        all_pos=everything,
        scene=obs["scene"], wrist=obs["wrist"], q=obs["q"], hand_pos=obs["hand_pos"], hand_rot=obs["hand_rot"],
        grip=obs["grip"], belt=obs["belt"], action=action, executed=executed, learn=np.float32(learn),
        target_pos=s.to_base(s.centre(t.target)),
        dest_pos=s.to_base(s.centre(t.dest)) if t.dest else np.full(3, np.nan),
        wrist_cam_pos=s.to_base(s.d.cam_xpos[i]), wrist_cam_rot=s.R_base.T @ s.d.cam_xmat[i].reshape(3, 3))


def save_demo(env, seed, root, row, log) -> dict:
    """log: one dict of one_step per action. Returns the line for the list of all seeds."""
    out = folder(root, seed)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")     # a demo appears only when it is complete
    tmp.mkdir(parents=True, exist_ok=True)
    for cam in ("scene", "wrist"):
        _write_video(tmp / f"{cam}.mp4", [x[cam] for x in log], round(1 / CONTROL_DT))
    rows = {k: np.stack([x[k] for x in log]).astype(np.float32) for k in log[0] if k not in ("scene", "wrist")}
    cam = env.camera_info()
    np.savez_compressed(tmp / "data.npz", **rows, scene_cam_K=cam["K"], scene_cam_pos=cam["pos"],
                        scene_cam_rot=cam["rot"], wrist_cam_K=env.camera_info(WRIST_CAM)["K"],
                        meta=json.dumps(dict(row, saved=True, format=FORMAT, dt=CONTROL_DT)))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    size = sum(f.stat().st_size for f in out.iterdir())
    return dict(row, saved=True, kb=round(size / 1024))


def load_demo(path, images: bool = True) -> dict:
    path = Path(path)
    with np.load(path / "data.npz") as z:
        demo = {k: z[k] for k in z.files}
    demo["meta"] = json.loads(str(demo["meta"]))
    if images:
        for cam in ("scene", "wrist"):
            demo[cam] = np.stack(imageio.mimread(path / f"{cam}.mp4", memtest=False))[..., :3]
    return demo


def check_demo(path) -> str:
    """Empty text when the demo is complete and makes sense, else what is wrong."""
    try:
        d = load_demo(path)
    except Exception as e:                                   # any unreadable file is a finding, not a crash
        return f"cannot be read: {type(e).__name__} {e}"
    n = d["meta"]["steps"]
    for k in ("q", "hand_pos", "hand_rot", "grip", "action", "executed", "target_pos", "scene", "wrist"):
        if len(d[k]) != n:
            return f"{k} has {len(d[k])} rows, expected {n}"
        if not np.isfinite(d[k]).all():
            return f"{k} holds invalid numbers"
    if np.abs(d["action"]).max() > 1 + 1e-6 or np.abs(d["executed"]).max() > 1 + 1e-6:
        return "action outside [-1, 1]"
    if d["scene"][int(np.argmax(d["learn"] > 0)) if d["meta"].get("taken_at") else 0].std() < 3:     # the model's own steps have no pictures
        return "first picture is empty"
    if not d["meta"]["pushes"] and not np.allclose(d["action"], d["executed"]):
        return "executed action differs without a push"
    return ""


def replay_demo(env: HouseEnv, path) -> tuple[bool, float]:
    """Rebuild the scene from its seed and play the saved actions blindly.

    Returns success and the largest difference in hand position (metres) from the recording.
    """
    d = load_demo(path, images=False)
    m = d["meta"]
    env.use(m.get("arm", "franka"))
    env.cfg.wide, env.cfg.stand, env.cfg.many = m.get("wide", False), m.get("stand", False), m.get("many", False)
    env.cfg.even = m.get("even", False)
    env.go(m.get("where", "houses"))
    obs = env.reset_case(m["seed"], m["case_asked"]) if m.get("case") else \
        lessons.begin(env, m["seed"], lessons.plan(m["seed"], env, "turn" if m["lesson"] == "turn" else "")) if m.get("lesson") else \
        env.reset(m["seed"], room=m["room"], words=tuple(m["words"]))
    info, worst, env.cfg.max_steps = dict(success=False), 0.0, max(env.cfg.max_steps, m["steps"] + 1)
    if env.task.command != m["command"]:
        return False, np.inf
    for i, a in enumerate(d["executed"]):
        worst = max(worst, float(np.linalg.norm(obs["hand_pos"] - d["hand_pos"][i])))
        obs, done, info = env.step(a)
        if done:
            break
    return bool(info["success"]), worst
