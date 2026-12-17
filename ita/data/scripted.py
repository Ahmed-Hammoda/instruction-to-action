"""Step 34: a scripted pick-and-place robot that uses the simulator's knowledge of where things are, to generate NEW
demos of object -> place combinations that the human demos never show (e.g. the cream cheese on the stove).

Why: the skill model always picks the right object but cannot place it where it has never seen that object go
(place skills seen with 1-4 objects). More DIFFERENT combinations per place should teach "go to the stove" for any
object. The combinations used in the composition TEST are never generated (they stay new).

The controller moves the end effector through waypoints with the same 7-D delta actions as the human demos
(OSC_POSE, 20 Hz, |a| <= 1 = 5 cm / 0.5 rad per step), gripper -1 open / +1 closed:
    above object -> down to grasp height -> close -> lift -> above place -> down -> open -> up
The gripper points down (start orientation kept); its yaw is turned to the object's yaw for boxes.

    demo = ScriptedPickPlace(sim).run("cream_cheese_1", "flat_stove_1_cook_region")
    demo -> {"success": bool, "frames": [...], "states": (T, 8), "actions": (T, 7)}
"""

from __future__ import annotations

import numpy as np

from ita.eval.rollout import obs_to_frame, obs_to_state

POS_SCALE, ROT_SCALE = 0.05, 0.5          # OSC_POSE output_max: action 1 = 5 cm / 0.5 rad per control step


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    if a < 1e-6:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a))
    return v * a


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class ScriptedPickPlace:
    def __init__(self, sim, speed: float = 0.6, record: bool = True, rng: np.random.Generator | None = None):
        """sim: a loaded and reset ita.eval.sim.LiberoSim. speed: max |action| for moves (human demos ~0.3-1)."""
        self.sim, self.speed, self.record = sim, speed, record
        self.rng = rng or np.random.default_rng(0)
        self.E = sim.env.env

    # ------------------------------------------------------------------ scene geometry
    def obj_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        o = self.E.objects_dict[name]
        bid = self.E.sim.model.body_name2id(o.root_body)
        return self.E.sim.data.body_xpos[bid].copy(), self.E.sim.data.body_xmat[bid].reshape(3, 3).copy()

    def bbox(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """World axis-aligned box (lo, hi) of the object's collision geoms (LIBERO's own size fields are often
        defaults, e.g. 2.5 cm radius for the bowl AND the plate)."""
        m, d = self.E.sim.model, self.E.sim.data
        root = m.body_name2id(self.E.objects_dict[name].root_body)
        mm = m._model
        bodies = {root}
        for b in range(mm.nbody):                            # the object's body subtree
            p = b
            while p != 0 and p not in bodies:
                p = mm.body_parentid[p]
            if p in bodies:
                bodies.add(b)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        for g in range(mm.ngeom):
            if mm.geom_bodyid[g] not in bodies or mm.geom_contype[g] == 0 and mm.geom_conaffinity[g] == 0:
                continue
            c, h = mm.geom_aabb[g, :3], mm.geom_aabb[g, 3:]
            pts = d.geom_xpos[g] + (c + signs * h) @ d.geom_xmat[g].reshape(3, 3).T
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        return lo, hi

    def place_point(self, target: str) -> tuple[np.ndarray, float]:
        """(x, y, z) of the place's surface and its height above the table: a region site or an object."""
        if target in self.E.objects_dict:
            p, _ = self.obj_pose(target)
            top = p[2] + float(self.E.objects_dict[target].top_offset[2])
            return np.array([p[0], p[1], top]), top
        site = self.E.object_sites_dict[target]
        sid = self.E.sim.model.site_name2id(site.name)
        p = self.E.sim.data.site_xpos[sid].copy()
        return p, p[2]

    # ------------------------------------------------------------------ low-level motion
    def _state(self):
        o = self.sim.obs
        return o["robot0_eef_pos"].copy(), quat_to_mat(o["robot0_eef_quat"])

    def _act(self, a: np.ndarray, out: dict) -> bool:
        if self.record:
            fr = obs_to_frame(self.sim.obs, self.sim.flip)
            out["frames"].append(fr)
            out["states"].append(fr["state"])
        else:
            out["states"].append(obs_to_state(self.sim.obs))
        out["actions"].append(a.astype(np.float32))
        self.sim._cameras(self.record)
        self.sim.obs, _, done, _ = self.sim.env.step(a.astype(np.float64).tolist())
        hook = getattr(self.sim, "on_guide_step", None)          # Step 36: the live app draws the helper's moves
        if hook is not None:
            hook()
        return bool(done)

    def move(self, target: np.ndarray, R_goal: np.ndarray, grip: float, out: dict, tol: float = 0.006,
             max_steps: int = 120, speed: float | None = None) -> bool:
        """Drive the gripper to `target` (and orientation R_goal) with proportional delta actions."""
        speed = speed or self.speed
        for _ in range(max_steps):
            p, R = self._state()
            err = target - p
            if np.linalg.norm(err) < tol:
                return True
            dp = err / POS_SCALE * 1.5                       # P-gain: slows down near the goal like a human
            n = np.linalg.norm(dp)
            if n > speed:
                dp *= speed / n
            dr = np.clip(mat_to_axis_angle(R_goal @ R.T) / ROT_SCALE * 1.5, -0.5, 0.5)
            a = np.concatenate([dp, dr, [grip]])
            if self._act(a, out):
                return True
        return False

    def hold(self, grip: float, steps: int, out: dict) -> None:
        p, R = self._state()
        for _ in range(steps):
            q, Rc = self._state()
            dp = np.clip((p - q) / POS_SCALE * 1.5, -0.3, 0.3)
            a = np.concatenate([dp, np.zeros(3), [grip]])
            if self._act(a, out):
                return

    # ------------------------------------------------------------------ the whole demo
    def local_extent(self, name: str) -> np.ndarray:
        """Size of the object along its OWN x and y axes (to grasp a box across its short side)."""
        lo, hi = self.bbox(name)
        _, M = self.obj_pose(name)
        c = (lo + hi) / 2
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        loc = (corners - c) @ M                              # world -> object frame (approximate for rotated boxes)
        return loc.max(0) - loc.min(0)

    HOLLOW = ("bowl", "mug", "cup")                          # grasped at the rim, not in the middle

    def grasp_pose(self, obj: str, R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grasp point and gripper orientation. The Panda fingers close along the gripper's y axis, which is the
        world y axis at the start orientation (gripper pointing down)."""
        lo, hi = self.bbox(obj)
        c = (lo + hi) / 2
        h = hi[2] - lo[2]
        _, M = self.obj_pose(obj)
        if any(k in obj for k in self.HOLLOW):
            # Rim: fingers pinch the wall nearest to the robot's side (+y half of the object), yaw 0.
            r = (hi[1] - lo[1]) / 2
            return np.array([c[0], c[1] + r - 0.012, hi[2] - 0.02]), R0
        ex, ey = self.local_extent(obj)[:2]
        if max(ex, ey) < 1.3 * min(ex, ey):                  # round (bottle, can, jar): no turn, like the humans
            return np.array([c[0], c[1], max(lo[2] + 0.012, hi[2] - min(0.03, 0.5 * h))]), R0
        yaw = np.arctan2(M[1, 0], M[0, 0])                   # object x axis in the world
        if ex < ey:                                          # close the fingers across the SHORT side
            yaw += np.pi / 2
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2          # the gripper is symmetric: smallest turn
        z = max(lo[2] + 0.012, hi[2] - min(0.03, 0.5 * h))   # near the top (bottle neck), never into the table
        return np.array([c[0], c[1], z]), rot_z(yaw) @ R0

    def surface(self, target: str) -> np.ndarray:
        """Point to put the object on: a region site, or the top centre of an object (plate, bowl, basket).
        Containers ("basket_1_contain_region"): above the container's rim, so the hand does not hit its edge."""
        if target in self.E.objects_dict:
            lo, hi = self.bbox(target)
            return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
        p = self.place_point(target)[0]
        if target.endswith("_contain_region"):
            owner = target[: -len("_contain_region")]
            for k in (owner, owner.rsplit("_", 1)[0]):           # basket_1 / desk_caddy_1_front -> desk_caddy_1
                if k in self.E.objects_dict:
                    p[2] = max(p[2], self.bbox(k)[1][2])
                    break
        return p

    def run(self, obj: str, target: str, jitter: float = 0.004) -> dict:
        out = {"frames": [], "states": [], "actions": [], "success": False}
        p0, R0 = self._state()
        grasp, R_grasp = self.grasp_pose(obj, R0)
        grasp = grasp + self.rng.normal(0, jitter, 3) * [1, 1, 0]       # small variation between demos
        ok = self.move(grasp + [0, 0, 0.10], R_grasp, -1, out) and self.move(grasp, R_grasp, -1, out, speed=0.4)
        self.hold(1, 12, out)                                            # close
        ok = ok and self.move(grasp + [0, 0, 0.15], R_grasp, 1, out)
        out["t_lift"] = len(out["actions"])                              # pick piece = [0, t_lift)
        p, _ = self._state()
        lo, hi = self.bbox(obj)
        below = p[2] - lo[2]                                             # gripper height above the object's bottom
        off = p[:2] - (lo[:2] + hi[:2]) / 2                              # hand vs object centre (rim grasps!)
        s = self.surface(target)
        release = np.array([s[0] + off[0], s[1] + off[1], s[2] + below + 0.012])  # object CENTRE over the target,
        # its bottom 1.2 cm above the surface (2 cm let tall bottles tip over when the gripper opened)
        hover = np.array([s[0], s[1], max(p[2], release[2] + 0.06)])
        ok = ok and self.move(hover, R_grasp, 1, out) and self.move(release, R_grasp, 1, out, speed=0.4)
        self.hold(-1, 10, out)                                           # open
        p, _ = self._state()
        self.move(p + [0, 0, 0.08], R_grasp, -1, out, max_steps=30)
        self.hold(-1, 8, out)                                            # let the object settle
        out["success"] = bool(self.sim.success())
        out["states"] = np.stack(out["states"])
        out["actions"] = np.stack(out["actions"])
        return out
