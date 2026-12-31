"""HouseEnv: a new room, robot place, set of objects, look and command for every seed."""
from dataclasses import dataclass

import mujoco
import numpy as np

from ita_sim import assets, bases, cases, places, skills, tasks
from ita_sim.arms import ARMS
from ita_sim.robot import CONTROL_DT, HandController, Kinematics, SimArm, rotmat
from ita_sim.rooms import RoomMap
from ita_sim.scene import SCENE_CAM, WRIST_CAM, Placed, Scene
from ita_sim.vary import place_camera, vary_look


HOUSE_BASE = {0: "cabinet", 2: "mobile", 3: "frame", 4: "cabinet"}     # kitchen, living room, bedroom, bathroom
PATH = 64                                # so many steps of its own way the hand remembers (4 seconds)


def kind_of(name: str):
    """The class of a job of cases.py or of a skill of skills.py."""
    return cases.CASES.get(name) or skills.SKILLS[name]


class SceneError(RuntimeError):
    """No valid scene was found for this seed."""


@dataclass
class EnvConfig:
    split: str = "train"                 # rooms: train / val / test
    object_split: str | None = None      # objects: train / test, default follows split
    rooms: tuple = ()                    # use only these rooms
    skills: tuple = ("pick", "place")
    arm: str = "franka"                  # one of arms.ARMS
    max_extra: int = 3                   # extra objects on the surface, only there to confuse
    look: float = 1.0                    # strength of light and colour changes
    image_size: tuple = (240, 320)       # height, width
    images: bool = True                  # False: no camera images in the observation (faster)
    max_steps: int = 300                 # 20 seconds
    hold_steps: int = 5                  # the goal must stay true this long
    wide: bool = False                   # more different places of the camera, the stand and the hand at the start (version 3)
    even: bool = False                   # jobs: rare colours of buttons are asked for more often (demos only)
    many: bool = False                   # all kinds of objects and more ways to say it (version 3, second part)
    stand: bool = False                  # a real base under the arm that suits the place (bases.py); False: only a thin pillar (version 2)
    where: str = "houses"                # houses, places (workplaces: factory, laboratory, hospital, ...; places.py) or all


class HouseEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.rooms = list(self.cfg.rooms) or assets.list_rooms(self.cfg.split, self.cfg.where)
        if not self.rooms:
            raise FileNotFoundError(f"no '{self.cfg.split}' rooms in {assets.assets_dir()}")
        self.object_split = self.cfg.object_split or ("train" if self.cfg.split == "train" else "test")
        self.words = {i.word for i in assets.items(split=self.object_split)}
        self.can_pick = {i.word for i in assets.items(split=self.object_split) if i.graspable}
        self._kins, self._maps, self._renderers, self.scene, self.rejected = {}, {}, {}, None, []
        self.use(self.cfg.arm)

    def go(self, where: str):
        """The next scenes are in houses, places or all of them."""
        if where != self.cfg.where:
            self.cfg.where, self.rooms = where, assets.list_rooms(self.cfg.split, where)

    def use(self, arm: str):
        """The next scenes have this arm."""
        if arm not in self._kins:
            self._kins[arm] = Kinematics(arm)
        self.cfg.arm, self.kin, self.kind = arm, self._kins[arm], ARMS[arm]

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
        spot = self._maps[room].sample_spot(rng, near_far=(self.kind.near, self.kind.far), on_table=self.kind.on_table, space=self.kind.space, wide=self.cfg.wide)
        if spot is None:
            return f"room {room}: no free surface"
        base = ""
        if self.cfg.stand:
            base = "stand" if self.kind.on_table else places.BASE[room // 100] if room >= places.FIRST else HOUSE_BASE[room // 100]
            for _ in range(6):                                # a place where the base fits, or else the steel stand
                if bases.fits(self._maps[room], spot, base, spot.base[2] + self.kind.foot):
                    break
                spot = self._maps[room].sample_spot(rng, near_far=(self.kind.near, self.kind.far), space=self.kind.space, wide=self.cfg.wide) or spot
            else:
                base = "stand"
        words = [a] + ([b] if b else []) + list(extra)
        needed = len(words)
        gone = {assets.SAME_LOOK[w] for w in words if clear and w in assets.SAME_LOOK}
        gone |= {x for w in words for x in assets.NEW_CLASH.get(w, ())} - set(words)
        if self.cfg.many:
            gone |= {x for w in words for x in assets.alike(w)} - set(words)
        rest = [w for w in sorted(self.words) if w not in words and w not in gone]
        fewest, most = fill or (0, self.cfg.max_extra)
        n = min(int(rng.integers(fewest, most + 1)), len(rest))
        others = [str(w) for w in rng.choice(rest, n, replace=False)]
        if self.cfg.many:                                     # any of all kinds, but none that could be meant too
            pool, others = [w for w in (*assets.KINDS, *assets.NEW_KINDS, *assets.WORK_KINDS, *assets.LIB_KINDS) if w not in assets.HIDDEN], []
            while len(others) < n:
                w = str(rng.choice(pool))
                if not any(w == x or w in assets.alike(x) for x in words + others):
                    others.append(w)
        elif self.cfg.wide:                                   # about half of the others are of the new kinds
            new = [w for w in sorted(assets.NEW_KINDS) if w not in words
                   and not any(w in assets.NEW_CLASH.get(x, ()) or x in assets.NEW_CLASH.get(w, ()) for x in words)]
            swap = [str(w) for w in rng.choice(new, len(others), replace=False)]
            others = [x if rng.random() < 0.5 else w for w, x in zip(others, swap)]
        words += others
        placed = self._lay_out(rng, spot, words, needed, relation, {a, *lift}, lying)
        if placed is None or (fill and len(placed) < needed + 3):
            return "objects do not fit"

        why = self._put_together(rng, room, spot, placed, placed[:needed], gone, base)
        if why:
            return why
        s = self.scene
        self.task = tasks.Task(skill, placed[0], placed[1] if b else None, relation,
                               tasks.command(rng, skill, a, b, relation, self.cfg.many))
        self.task.begin(s)
        return "already done" if self.task.done(s) else None

    def _put_together(self, rng, room, spot, placed, must_see, gone=(), base="", case=None):
        """The scene with arm, look and camera. Returns what is wrong with it, or None."""
        self._close_renderers()
        self.scene = s = Scene(self._maps[room], spot, placed, self.cfg.image_size, gone, self.cfg.arm, base)
        self.base = base
        self.arm = SimArm(s.m, s.d, self.kin)
        q = self._start(rng)
        s.d.qpos[self.arm.jq] = q
        self.arm.command(q, 0.0)
        if hasattr(case, "prepare"):
            case.prepare(s)
        mujoco.mj_forward(s.m, s.d)
        if any(s.is_robot[g] != s.is_robot[h] for g, h, _ in s.contacts()):
            return "robot touches something"
        if self._blocked(must_see if case else placed):
            return "wall between robot and surface"
        s.run(300)
        for p in placed:
            if p.fixed:
                continue
            if not (70 < s.tilt(p) < 110 if p.lying else s.tilt(p) <= 12) or np.linalg.norm(s.centre(p)[:2] - p.xy) > 0.03:
                return f"{p.word} fell or rolled"
        vary_look(s, rng, self.cfg.look)
        if not place_camera(s, rng, must_see, self._count_pixels, wide=self.cfg.wide, size=self.kind.shrink):
            return "no clear camera view"
        self.ctrl = HandController(self.arm, self.kin)
        return None

    # ------------------------------------------------------------ real cases
    def reset_case(self, seed: int, name: str = "", room: int | None = None, tries: int = 25, form: str = "") -> dict:
        """A scene of cases.py: a moving line, an assembly, a repair, ... name: "" takes any that this arm can do.
        form: only this form of it, for the valve, the machine and the tester (Case.form)."""
        rng = np.random.default_rng([seed, 11])
        self.rejected = []
        mine = cases.can(self.cfg.arm)
        share = np.array([cases.SHARE[c] for c in mine])
        name = name or str(rng.choice(mine, p=share / share.sum()))
        pool = [room] if room else cases.rooms(kind_of(name), bool(self.kind.on_table), self.cfg.split)
        for _ in range(tries):
            why = self._try_case(rng, int(rng.choice(pool)), name, form)
            if why is None:
                self.steps, self.held, self.hits, self.path = 0, 0, [], []
                return self.observe()
            self.rejected.append(why)
        raise SceneError(f"seed {seed}, case {name}: no valid scene, reasons {self.rejected}")

    def _try_case(self, rng, room, name, form=""):
        if room not in self._maps:
            self._maps[room] = RoomMap(room)
        m, kind = self._maps[room], self.kind
        case, place, spot = kind_of(name)(self, rng), None, None
        if case.line:
            place = places.BUILD[room // 100](room)
            spot = cases.line_spot(kind, place, rng)
            wish = str(rng.choice(bases.BASES))
        else:
            wish = places.BASE[room // 100]
        case.form = form
        base = "stand"
        for _ in range(6):
            spot = spot if case.line else m.sample_spot(rng, near_far=(kind.near, kind.far), on_table=kind.on_table, space=kind.space, wide=self.cfg.wide)
            if spot is None:
                return f"room {room}: no free surface"
            if not kind.on_table and bases.fits(m, spot, wish, spot.base[2] + kind.foot):
                base = wish
                break
        try:
            case.build(spot, place)
        except cases.NoRoom as e:
            return str(e)
        why = self._put_together(rng, room, spot, case.placed, case.must_see, (), base, case)
        if why:
            return why
        self.task = case
        case.begin(self.scene)
        if not case.reachable():
            return "out of reach"
        return "already done" if case.done(self.scene) else None

    def models(self, w: str, lift: bool = False) -> list:
        """The models of this kind that this arm can get. lift: only those it can pick up. Hidden kinds are never trained, so all of theirs are new."""
        split = self.object_split
        pool = assets.lib_items(w, None if w in assets.HIDDEN else split) if w in assets.LIB_KINDS else assets.work_items(w, split) if w in assets.WORK_KINDS else \
            assets.new_items(w, split if self.cfg.wide else None) if w in assets.NEW_KINDS else assets.items(w, split)
        return [i for i in pool if (not lift or i.graspable) and i.size[2] * self.kind.shrink <= self.kind.tall]

    def _lay_out(self, rng, spot, words, needed, relation, lift, lying=()):
        """Random places for the objects on the free surface. Extras are left out when they do not fit.
        lift: objects that will be picked up."""
        placed = []
        for k, w in enumerate(words):
            pool = self.models(w, w in lift)
            if not pool:
                if k < needed:
                    return None                                       # every model of it is too tall for this arm
                continue
            p = Placed(pool[rng.integers(len(pool))], np.zeros(2), float(rng.uniform(-np.pi, np.pi)),
                       float(rng.uniform(0.92, 1.0)) * self.kind.shrink, w in lying)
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

    def _start(self, rng):
        """Joint angles at the start. wide: the hand begins up to 8 cm to the side or up and down and turned by up to 40
        degrees, so that the policy cannot learn the way by heart from where the hand is."""
        q = self.kin.home + rng.normal(0, 0.03, len(self.kin.home))
        if self.cfg.wide:
            far = 0.03 if self.kind.on_table else 0.08
            pos, rot = self.kin.fk(self.kin.home)
            pos, rot = pos + rng.uniform(-far, far, 3), rotmat([0, 0, rng.uniform(-0.7, 0.7)]) @ rot
            for _ in range(40):
                q = self.kin.ik(q, pos, rot, 1)
        return q

    def _blocked(self, placed):
        """Is there a wall or window between the robot and the objects?"""
        s, gid, z = self.scene, np.zeros(1, np.int32), self.scene.spot.height + 0.35
        for p in placed:
            goal, start = np.array([*p.xy, z]), np.array([*s.spot.base[:2], z])
            r = mujoco.mj_ray(s.m, s.d, goal, start - goal, None, 1, -1, gid)
            if 0 <= r < 1 and not s.is_robot[gid[0]]:
                return True
        return False

    # ------------------------------------------------------------ one more task on the same table
    def go_home(self, rng):
        """The arm is back at its start, with open fingers; the table stays as it is."""
        s, q = self.scene, self._start(rng)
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
        if self.task.skill == "case":
            self.task.update(s)
        s.run(round(CONTROL_DT / s.m.opt.timestep))
        self.steps += 1
        allowed = self.task.allowed if self.task.skill == "case" else {self.task.target.body} | ({self.task.dest.body} if self.task.dest else set())
        hit = s.robot_hit(allowed, table=60.0 if self.kind.one_jaw or self.task.target.kind.floor == assets.FLAT else 0.0)
        if hit:
            self.hits.append(hit)
        self.held = self.held + 1 if self.task.done(s) else 0
        success = self.held >= self.cfg.hold_steps
        info = dict(success=success, hit=hit, hits=len(self.hits), steps=self.steps)
        return self.observe(), success or self.steps >= max(self.cfg.max_steps, getattr(self.task, "limit", 0)), info

    def observe(self) -> dict:
        """Only things a real robot also has: cameras, its own joints, and the command."""
        a = self.arm.state()
        s = self.scene                                      # a real line tells how fast its belt runs
        belt = s.R_base.T @ np.array([s.speed, 0, 0]) if s.belt else np.zeros(3)
        obs = dict(command=self.task.command, belt=belt.astype(np.float32), q=a.q.astype(np.float32), hand_pos=a.pos.astype(np.float32),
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
        more = dict(look=self.kind.look) if camera == WRIST_CAM else {}
        return dict(more, K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), pos=self.scene.to_base(d.cam_xpos[i]),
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
