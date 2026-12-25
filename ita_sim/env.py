"""HouseEnv: a new room, robot place, set of objects, look and command for every seed."""
from dataclasses import dataclass

import mujoco
import numpy as np

from ita_sim import assets, tasks
from ita_sim.robot import CONTROL_DT, HOME, HandController, Kinematics, SimFranka
from ita_sim.rooms import RoomMap
from ita_sim.scene import SCENE_CAM, WRIST_CAM, Placed, Scene
from ita_sim.vary import place_camera, vary_look


PATH = 64                                # so many steps of its own way the hand remembers (4 seconds)


class SceneError(RuntimeError):
    """No valid scene was found for this seed."""


@dataclass
class EnvConfig:
    split: str = "train"                 # rooms: train / val / test
    object_split: str | None = None      # objects: train / test, default follows split
    rooms: tuple = ()                    # use only these rooms
    skills: tuple = ("pick", "place")
    max_extra: int = 3                   # extra objects on the surface, only there to confuse
    look: float = 1.0                    # strength of light and colour changes
    image_size: tuple = (240, 320)       # height, width
    images: bool = True                  # False: no camera images in the observation (faster)
    max_steps: int = 300                 # 20 seconds
    hold_steps: int = 5                  # the goal must stay true this long


class HouseEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.rooms = list(self.cfg.rooms) or assets.list_rooms(self.cfg.split)
        if not self.rooms:
            raise FileNotFoundError(f"no '{self.cfg.split}' rooms in {assets.assets_dir()}")
        self.object_split = self.cfg.object_split or ("train" if self.cfg.split == "train" else "test")
        self.words = {i.word for i in assets.items(split=self.object_split)}
        self.can_pick = {i.word for i in assets.items(split=self.object_split) if i.graspable}
        self.kin = Kinematics()
        self._maps, self._renderers, self.scene, self.rejected = {}, {}, None, []

    # ------------------------------------------------------------ building a scene
    def reset(self, seed: int, room: int | None = None, skill: str | None = None,
              words: tuple | None = None, tries: int = 25, extra=(), lift=(), lying=(), fill=None,
              clear=False) -> dict:
        """words = (target, destination or None, relation) asks for one exact task, e.g. ("egg", "bowl", "in").

        For the scenes of lessons.py. extra: these must be on the table too, and in view. lift: it must be possible to
        lift these as well. lying: these lie on their side. fill = (fewest, most) other objects. clear: nothing is there
        that looks the same as one of the asked objects (assets.SAME_LOOK).
        """
        rng = np.random.default_rng(seed)
        self.rejected = []
        if words:
            skill = "place" if words[1] else "pick"
        skill = skill or str(rng.choice(self.cfg.skills))
        words = words or tasks.sample_words(rng, skill, self.words, self.can_pick)            # fixed, so hard scenes do not change the mix
        for _ in range(tries):
            why = self._try_scene(rng, room or int(rng.choice(self.rooms)), skill, *words, extra, lift, lying, fill, clear)
            if why is None:
                self.steps, self.held, self.hits, self.path = 0, 0, [], []
                return self.observe()
            self.rejected.append(why)
        raise SceneError(f"seed {seed}: no valid scene, reasons {self.rejected}")

    def _try_scene(self, rng, room, skill, a, b, relation, extra=(), lift=(), lying=(), fill=None, clear=False):
        """Build one random scene. Returns None when it is good, else the reason it is not."""
        if room not in self._maps:
            self._maps[room] = RoomMap(room)
        spot = self._maps[room].sample_spot(rng)
        if spot is None:
            return f"room {room}: no free surface"
        words = [a] + ([b] if b else []) + list(extra)
        needed = len(words)
        gone = {assets.SAME_LOOK[w] for w in words if clear and w in assets.SAME_LOOK}
        rest = [w for w in sorted(self.words) if w not in words and w not in gone]
        fewest, most = fill or (0, self.cfg.max_extra)
        n = min(int(rng.integers(fewest, most + 1)), len(rest))
        words += [str(w) for w in rng.choice(rest, n, replace=False)]
        placed = self._lay_out(rng, spot, words, needed, relation, {a, *lift}, lying)
        if placed is None or (fill and len(placed) < needed + 3):
            return "objects do not fit"

        self._close_renderers()
        self.scene = s = Scene(self._maps[room], spot, placed, self.cfg.image_size, gone)
        self.arm = SimFranka(s.m, s.d, self.kin)
        q = HOME + rng.normal(0, 0.03, 7)
        s.d.qpos[self.arm.jq] = q
        self.arm.command(q, 0.0)
        mujoco.mj_forward(s.m, s.d)
        if any(s.is_robot[g] != s.is_robot[h] for g, h, _ in s.contacts()):
            return "robot touches something"
        if self._blocked():
            return "wall between robot and surface"
        mujoco.mj_step(s.m, s.d, 300)
        for p in placed:
            if not (70 < s.tilt(p) < 110 if p.lying else s.tilt(p) <= 12) or np.linalg.norm(s.centre(p)[:2] - p.xy) > 0.03:
                return f"{p.word} fell or rolled"
        vary_look(s, rng, self.cfg.look)
        if not place_camera(s, rng, placed[:needed], self._count_pixels):
            return "no clear camera view"
        self.ctrl = HandController(self.arm, self.kin)
        self.task = tasks.Task(skill, placed[0], placed[1] if b else None, relation,
                               tasks.command(rng, skill, a, b, relation))
        self.task.begin(s)
        return "already done" if self.task.done(s) else None

    def _lay_out(self, rng, spot, words, needed, relation, lift, lying=()):
        """Random places for the objects on the free surface. Extras are left out when they do not fit.
        lift: objects that will be picked up."""
        placed = []
        for k, w in enumerate(words):
            pool = [i for i in assets.items(w, self.object_split) if w not in lift or i.graspable]
            p = Placed(pool[rng.integers(len(pool))], np.zeros(2), float(rng.uniform(-np.pi, np.pi)),
                       float(rng.uniform(0.92, 1.0)), w in lying)
            ok = spot.margin > p.radius + (0.025 if w in lift else 0.0)   # room for the fingers
            for i, o in enumerate(placed):
                gap = 0.05
                if relation == "next to" and k < needed and 1 in (i, k):  # the place and everything that may go there
                    gap = tasks.NEXT_TO + 0.05                            # must not be solved from the start
                ok &= np.linalg.norm(spot.cells - o.xy, axis=1) > p.radius + o.radius + gap
            if not ok.any():
                if k < needed:
                    return None
                continue
            p.xy = spot.cells[rng.choice(np.flatnonzero(ok))] + rng.uniform(-0.015, 0.015, 2)
            placed.append(p)
        if relation == "next to" and not len(self.free_next_to(placed, spot)):
            return None
        return placed

    @staticmethod
    def free_next_to(placed, spot):
        """Surface points where the target fits beside the destination."""
        a, b = placed[0], placed[1]
        r = np.linalg.norm(spot.cells - b.xy, axis=1)
        near = a.radius + b.radius
        ok = (spot.margin > a.radius) & (r > near + 0.02) & (r < near + tasks.NEXT_TO - 0.02)
        for o in placed[2:]:
            ok &= np.linalg.norm(spot.cells - o.xy, axis=1) > a.radius + o.radius + 0.03
        return spot.cells[ok]

    def _blocked(self):
        """Is there a wall or window between the robot and the objects?"""
        s, gid, z = self.scene, np.zeros(1, np.int32), self.scene.spot.height + 0.35
        for p in s.placed:
            goal, start = np.array([*p.xy, z]), np.array([*s.spot.base[:2], z])
            r = mujoco.mj_ray(s.m, s.d, goal, start - goal, None, 1, -1, gid)
            if 0 <= r < 1 and not s.is_robot[gid[0]]:
                return True
        return False

    # ------------------------------------------------------------ one more task on the same table
    def go_home(self, rng):
        """The arm is back at its start, with open fingers; the table stays as it is."""
        s, q = self.scene, HOME + rng.normal(0, 0.03, 7)
        s.d.qpos[self.arm.jq] = q
        s.d.qvel[:] = 0
        self.arm.command(q, 0.0)
        mujoco.mj_forward(s.m, s.d)
        mujoco.mj_step(s.m, s.d, 300)
        self.ctrl = HandController(self.arm, self.kin)

    def give_task(self, words, rng=None, command: str = "") -> str | None:
        """A new task with what is on the table now. Returns why that is not possible, or None when it is."""
        s, (a, b, relation) = self.scene, words
        here = {p.word: p for p in s.placed}
        main = [here[w] for w in (a, b) if w]
        s.placed = main + [p for p in s.placed if not any(p is x for x in main)]           # the target always comes first
        for p in s.placed:
            p.xy = s.centre(p)[:2].copy()
        skill = "place" if b else "pick"
        self.task = tasks.Task(skill, main[0], main[1] if b else None, relation, command or tasks.command(rng, skill, a, b, relation))
        self.task.begin(s)
        self.steps, self.held, self.hits, self.path = 0, 0, [], []
        if min(self._count_pixels(main)) < 40:
            return "the camera does not see it"
        if self.task.done(s):
            return "already done"
        return "no free place" if relation == "next to" and not len(self.free_next_to(s.placed, s.spot)) else None

    # ------------------------------------------------------------ running
    def step(self, action):
        """One 66 ms action. Returns observation, done, info."""
        s = self.scene
        self.ctrl.act(action)
        mujoco.mj_step(s.m, s.d, round(CONTROL_DT / s.m.opt.timestep))
        self.steps += 1
        allowed = {self.task.target.body} | ({self.task.dest.body} if self.task.dest else set())
        hit = s.robot_hit(allowed)
        if hit:
            self.hits.append(hit)
        self.held = self.held + 1 if self.task.done(s) else 0
        success = self.held >= self.cfg.hold_steps
        info = dict(success=success, hit=hit, hits=len(self.hits), steps=self.steps)
        return self.observe(), success or self.steps >= self.cfg.max_steps, info

    def observe(self) -> dict:
        """Only things a real robot also has: cameras, its own joints, and the command."""
        a = self.arm.state()
        obs = dict(command=self.task.command, q=a.q.astype(np.float32), hand_pos=a.pos.astype(np.float32),
                   hand_rot=a.rot.astype(np.float32), grip=np.float32(a.grip))
        if len(self.path) <= self.steps:                    # one row per step, also when it is looked at twice
            self.path.append(np.r_[obs["hand_pos"], obs["grip"]])
        obs["path"] = np.stack(self.path[-PATH:])
        if self.cfg.images:
            obs["scene"], obs["wrist"] = self.render(SCENE_CAM), self.render(WRIST_CAM)
        return obs

    # ------------------------------------------------------------ cameras
    def render(self, camera=SCENE_CAM, mode: str = "rgb"):
        """mode: rgb (uint8), depth (metres) or seg (geom ids)."""
        kind = "seg" if mode == "seg" else "rgb"
        if kind not in self._renderers:
            quality = self.scene.m.vis.quality
            smooth = int(quality.offsamples)
            if kind == "seg":
                quality.offsamples = 0                  # edge smoothing would mix the ids of two objects
            self._renderers[kind] = mujoco.Renderer(self.scene.m, *self.cfg.image_size)
            quality.offsamples = smooth
            if kind == "seg":
                self._renderers[kind].enable_segmentation_rendering()
        r = self._renderers[kind]
        if mode == "depth":
            r.enable_depth_rendering()
        r.update_scene(self.scene.d, camera)
        out = r.render().copy()
        if mode == "depth":
            r.disable_depth_rendering()
        return out

    def camera_info(self, camera=SCENE_CAM) -> dict:
        """Lens and position of a camera in the robot base frame, as measured on a real setup."""
        m, d = self.scene.m, self.scene.d
        i = m.camera(camera).id
        h, w = self.cfg.image_size
        f = h / 2 / np.tan(np.radians(m.cam_fovy[i]) / 2)
        return dict(K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), pos=self.scene.to_base(d.cam_xpos[i]),
                    rot=self.scene.R_base.T @ d.cam_xmat[i].reshape(3, 3))

    def _count_pixels(self, objects):
        seg = self.render(SCENE_CAM, "seg")
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        bodies = np.where(geom >= 0, self.scene.root[self.scene.m.geom_bodyid[np.maximum(geom, 0)]], -1)
        return [int((bodies == p.body).sum()) for p in objects]

    def _close_renderers(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    def close(self):
        self._close_renderers()
