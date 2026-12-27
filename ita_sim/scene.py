"""Put a room, the robot, a camera and our own objects together into one MuJoCo model."""
import itertools
from dataclasses import dataclass

import mujoco
import numpy as np

from ita_sim import assets, bases
from ita_sim.arms import ARMS, robot_spec
from ita_sim.assets import ALL_KINDS, KINDS, NEW_ROOM_WORDS, ROOM_KG, ROOM_WORDS, UPRIGHT, Item
from ita_sim.robot import PREFIX
from ita_sim.rooms import RoomMap, Spot

SCENE_CAM, WRIST_CAM = "scene_cam", PREFIX + "wrist_cam"
BODY, JOINT, GEOM = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_GEOM


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@dataclass
class Placed:
    """An object we put in the scene."""
    item: Item
    xy: np.ndarray
    yaw: float
    stretch: float = 1.0      # small random change of size
    lying: bool = False       # starts on its side
    fixed: bool = False       # does not move
    z: float | None = None    # height of what it stands on, when that is not the usual surface
    body: int = -1            # filled in after compiling
    qadr: int = -1

    @property
    def word(self):
        return self.item.word

    @property
    def kind(self):
        return ALL_KINDS[self.item.word]

    @property
    def size(self):
        return self.item.size * self.stretch

    @property
    def radius(self):
        if self.lying:
            return float(np.hypot(self.size[2], self.size[:2].min()) / 2)
        return self.item.radius * self.stretch


def _resize(spec, s):
    for mesh in spec.meshes:
        mesh.scale = np.array(mesh.scale) * s
    for g in spec.geoms:
        g.pos = np.array(g.pos) * s
        if g.type != mujoco.mjtGeom.mjGEOM_MESH:
            g.size = np.array(g.size) * s
    for x in [*spec.bodies, *spec.sites]:
        x.pos = np.array(x.pos) * s


class Scene:
    def __init__(self, room_map: RoomMap, spot: Spot, placed: list[Placed], image_size=(240, 320), gone=(), arm: str = "franka", base: str = ""):
        """gone: kinds of objects that are taken out of the room, besides those that are placed. base: one of bases.BASES,
        or "" for the thin pillar of version 2."""
        self.room, self.spot, self.placed = room_map.room, spot, placed
        spec = assets.room_spec(self.room)
        spec.visual.global_.offheight = max(image_size[0], 480)
        spec.visual.global_.offwidth = max(image_size[1], 640)

        # the room must not hold a second object that fits the command
        info = assets.room_objects(self.room)
        used = {p.word for p in placed} | set(gone)
        for b in list(spec.worldbody.bodies):
            o = info.get(b.name)
            if o and not o["is_static"] and (ROOM_WORDS.get(o["category"]) or NEW_ROOM_WORDS.get(o["category"])) in used:
                spec.delete(b)

        robot = robot_spec(arm)
        for b in robot.bodies:
            if b.name != "world":
                b.gravcomp = 1
        x, y, z = spot.base
        q = [np.cos(spot.yaw / 2), 0, 0, np.sin(spot.yaw / 2)]
        spec.attach(robot, prefix=PREFIX, frame=spec.worldbody.add_frame(pos=spot.base, quat=q))
        small = bool(ARMS[arm].on_table)
        if base:
            bases.add_base(spec, spot, z + ARMS[arm].foot, base, PREFIX, small, room_map.free_around(spot.base[:2], small))
        else:
            tall = max((z - spot.ground) / 2 - 0.002, 0.01)
            g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.045 if small else 0.07, tall, 0],
                                        pos=[x, y, (z + spot.ground) / 2], rgba=[0.25, 0.25, 0.28, 1])
            g.name = PREFIX + "pedestal"
        spec.worldbody.add_camera(name=SCENE_CAM, pos=[0, 0, 2], fovy=50)

        for i, p in enumerate(placed):
            o = assets.object_spec(p.item)
            _resize(o, p.item.scale * p.stretch)
            if p.fixed:
                for j in [j for j in o.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]:
                    o.delete(j)
            elif not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in o.joints):
                o.worldbody.first_body().add_freejoint()            # the alarm clocks are fixed in the library
            for x in o.sites:
                x.group = 5                                         # helper shapes of the library, not to be seen
            pos, quat = self._pose(p) if p.fixed else ([0, 0, 0], [1, 0, 0, 0])
            p.name = f"obj{i}/{o.worldbody.first_body().name}"
            spec.attach(o, prefix=f"obj{i}/", frame=spec.worldbody.add_frame(pos=pos, quat=quat))

        self.m = m = spec.compile()
        self.d = d = mujoco.MjData(m)
        self.root = np.array(m.body_rootid)
        belt = mujoco.mj_name2id(m, JOINT, "belt")                   # a conveyor that moves, see run()
        self.belt, self.speed, self.way = (int(m.jnt_qposadr[belt]), int(m.jnt_dofadr[belt])) if belt >= 0 else None, 0.0, 0.0
        if belt >= 0:
            m.opt.noslip_iterations = 0                              # with so many parts it takes 3/4 of the time and changes nothing
        self.seams = [g for g in range(m.ngeom) if self.name(GEOM, g).startswith("seam_")]
        for i, p in enumerate(placed):
            for g in np.flatnonzero(self.root[m.geom_bodyid] == mujoco.mj_name2id(m, BODY, p.name)) if p.fixed else ():
                m.geom_condim[g], m.geom_friction[g] = 6, [0.9, 0.015, 0.002]
            if p.fixed:
                p.body = mujoco.mj_name2id(m, BODY, p.name)
                continue
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == 0
                     and self.name(BODY, m.jnt_bodyid[j]).startswith(f"obj{i}/"))
            p.body, p.qadr = int(m.jnt_bodyid[j]), int(m.jnt_qposadr[j])
            a = m.jnt_dofadr[j]
            m.dof_damping[a:a + 3], m.dof_damping[a + 3:a + 6] = 0.01, 3e-4     # the library's 0.1 is like syrup
            self._set_weight(p.body, p.kind.kg * p.stretch ** 3)
            for g in np.flatnonzero(self.root[m.geom_bodyid] == p.body):
                m.geom_condim[g] = 6                                # with rolling resistance, or an egg rolls forever
                m.geom_friction[g] = [0.9, 0.015, 0.002]
                if p.item.hold:                                     # few corners touch the fingers; with their hard contact it spins away
                    m.geom_priority[g], m.geom_solref[g], m.geom_solimp[g, :3] = 1, [0.01, 1], [0.95, 0.99, 0.001]
        for name, o in info.items():
            word = ROOM_WORDS.get(o["category"])
            kg = KINDS[word].kg if word else ROOM_KG.get(o["category"])
            b = mujoco.mj_name2id(m, BODY, name)
            if kg and b >= 0 and not o["is_static"]:
                self._set_weight(b, kg)
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)

        for j in range(m.njnt):                                     # room objects start where they came to rest
            q = room_map.rest.get(self.name(JOINT, j))
            if q is not None:
                d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + len(q)] = q
        for p in placed:
            if p.fixed:
                continue
            R = rot_z(p.yaw)
            if p.lying:
                R = R @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
                k = p.item.scale * p.stretch
                box = np.array([[x, y, z] for x, y, z in itertools.product(*zip(p.item.lo, p.item.hi))]) * k @ R.T
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, (R @ UPRIGHT).ravel())
                d.qpos[p.qadr:p.qadr + 7] = [*(np.array([*p.xy, spot.height + 0.004]) - [*box.mean(0)[:2], box[:, 2].min()]), *quat]
                continue
            pos, quat = self._pose(p, 0.004)
            d.qpos[p.qadr:p.qadr + 7] = [*pos, *quat]
        rob = [self.name(BODY, b).startswith(PREFIX) for b in range(m.nbody)]
        self.is_robot = np.array([rob[m.geom_bodyid[g]] or self.name(GEOM, g) .startswith(PREFIX + "pedestal")
                                  for g in range(m.ngeom)])
        self.R_base = rot_z(spot.yaw)
        mujoco.mj_forward(m, d)

    def _pose(self, p: Placed, gap: float = 0.0):
        """Position and turn of the body of an upright object, `gap` above its surface."""
        R, c = rot_z(p.yaw), p.item.centre * p.stretch
        low = p.item.lo[2] * p.item.scale * p.stretch
        pos = np.array([*p.xy, (self.spot.height if p.z is None else p.z) - low + gap]) - R @ np.array([c[0], c[1], 0])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ UPRIGHT).ravel())
        return pos, quat

    def run(self, steps: int):
        """Let time pass. A belt is a very heavy body that always has the wanted speed but is put back all the time."""
        if self.belt is None:
            mujoco.mj_step(self.m, self.d, steps)
            return
        q, v = self.belt
        for _ in range(steps):
            self.d.qpos[q], self.d.qvel[v] = 0.0, self.speed
            mujoco.mj_step(self.m, self.d)
        self.d.qpos[q] = 0.0
        self.way += self.speed * steps * self.m.opt.timestep
        n = len(self.seams)
        long = 2 * self.m.geom_size[self.m.geom("belt").id][0]
        for i, g in enumerate(self.seams):
            self.m.geom_pos[g, 0] = (i * long / n + self.way) % long - long / 2

    def name(self, kind, i):
        return mujoco.mj_id2name(self.m, kind, i) or ""

    def _set_weight(self, body, kg):
        s = self.root == body
        total = self.m.body_mass[s].sum()
        if total > 0:
            self.m.body_mass[s] *= kg / total
            self.m.body_inertia[s] *= kg / total

    # ---- frames
    def to_base(self, p):
        return self.R_base.T @ (np.asarray(p) - self.spot.base)

    # ---- objects
    def rotation(self, p: Placed):
        """Rotation of the object's upright frame: only a turn about z means standing as designed."""
        return self.d.xmat[p.body].reshape(3, 3) @ UPRIGHT.T

    def corners(self, p: Placed):
        k = p.item.scale * p.stretch
        lo, hi = np.array(p.item.lo) * k, np.array(p.item.hi) * k
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return self.d.xpos[p.body] + c @ self.rotation(p).T

    def centre(self, p: Placed):
        return self.corners(p).mean(0)

    def z_range(self, p: Placed):
        z = self.corners(p)[:, 2]
        return float(z.min()), float(z.max())

    def tilt(self, p: Placed):
        return float(np.degrees(np.arccos(np.clip(self.rotation(p)[2, 2], -1, 1))))

    # ---- contacts
    def contacts(self):
        """(geom, geom, contact index) for every touching pair."""
        return [(*self.d.contact[i].geom, i) for i in range(self.d.ncon) if self.d.contact[i].dist < 0.0005]

    def touching(self, a: Placed, b: Placed | None = None):
        """Does object a touch object b (or the robot when b is None)?"""
        for g, h, _ in self.contacts():
            for u, v in ((g, h), (h, g)):
                if self.root[self.m.geom_bodyid[u]] == a.body:
                    if self.is_robot[v] if b is None else self.root[self.m.geom_bodyid[v]] == b.body:
                        return True
        return False

    def robot_hit(self, allowed: set[int], newton: float = 15.0, table: float = 0.0):
        """Name of something the robot pushes against with more than `newton`, or None.
        table: another limit for the surface the objects stand on; fingers that take a flat thing press on it a little."""
        f = np.zeros(6)
        for g, h, i in self.contacts():
            if self.is_robot[g] == self.is_robot[h]:
                continue
            other = self.m.geom_bodyid[h if self.is_robot[g] else g]
            if self.root[other] in allowed:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f)
            on_top = table and abs(self.d.contact[i].pos[2] - self.spot.height) < 0.01 and not any(p.body == self.root[other] for p in self.placed)
            if f[0] > (table if on_top else newton):
                return self.name(BODY, other) or "world"
        return None
