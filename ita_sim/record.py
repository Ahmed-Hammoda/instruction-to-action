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

from ita_sim import tasks
from ita_sim.env import HouseEnv, SceneError
from ita_sim.expert import Expert
from ita_sim.robot import CONTROL_DT
from ita_sim.scene import WRIST_CAM

FORMAT = 4                    # 3: learn (False for steps that are wrong on purpose), misses, shorter waits
                              # 4: after a miss the fingers stay closed until the hand is up again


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
              late_chance: float = 0.0) -> dict:
    """Play one seed and save it if it is clean. Returns one line for the list of all seeds."""
    rng = np.random.default_rng([seed, 1])                   # apart from the scene's own random numbers
    words = tasks.balanced_words(rng, env.words, env.can_pick)
    speed = float(rng.uniform(0.7, 1.0))
    room = int(rng.choice(env.rooms))                        # fixed, or rooms with large tables would win
    row = dict(seed=seed, words=words, speed=round(speed, 3), room=room, saved=False)
    try:
        env.reset(seed, room=room, words=words)
    except SceneError:
        return dict(row, why="no scene")
    s, t, push, log = env.scene, env.task, Push(rng, push_chance), []
    expert = Expert(env, speed, miss_chance, np.random.default_rng([seed, 2]), late_chance)

    def on_step(obs, action, executed):
        i = s.m.camera(WRIST_CAM).id
        log.append(dict(
            scene=obs["scene"], wrist=obs["wrist"], q=obs["q"], hand_pos=obs["hand_pos"], hand_rot=obs["hand_rot"],
            grip=obs["grip"], action=action, executed=executed, learn=np.float32(expert.learn),
            target_pos=s.to_base(s.centre(t.target)),
            dest_pos=s.to_base(s.centre(t.dest)) if t.dest else np.full(3, np.nan),
            wrist_cam_pos=s.to_base(s.d.cam_xpos[i]), wrist_cam_rot=s.R_base.T @ s.d.cam_xmat[i].reshape(3, 3)))

    r = expert.run(on_step, push)
    row.update(command=t.command, skill=t.skill, relation=t.relation, target=t.target.item.name,
               dest=t.dest.item.name if t.dest else "", steps=len(log), pushes=push.count, miss=expert.miss,
               late=expert.late, hits=int(r["hits"]))
    if not r["success"] or r["hits"]:
        return dict(row, why=r["why"] or "touched " + "/".join(sorted({h.split("_")[0] for h in env.hits})))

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
    if d["scene"][0].std() < 3:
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
    obs, info, worst = env.reset(m["seed"], room=m["room"], words=tuple(m["words"])), dict(success=False), 0.0
    if env.task.command != m["command"]:
        return False, np.inf
    for i, a in enumerate(d["executed"]):
        worst = max(worst, float(np.linalg.norm(obs["hand_pos"] - d["hand_pos"][i])))
        obs, done, info = env.step(a)
        if done:
            break
    return bool(info["success"]), worst
