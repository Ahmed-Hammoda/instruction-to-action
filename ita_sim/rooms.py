"""Look at a room once: where is the floor, where are free table tops, where can the robot stand."""
import os
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage

from ita_sim import assets, places

CELL = 0.04
COLLISION = np.array([0, 0, 0, 1, 1, 1], np.uint8)       # geom groups that hold the physics shapes
VISIBLE = np.array([1, 1, 1, 0, 0, 0], np.uint8)         # geom groups that the cameras show
NOT_A_TABLE = ("chair", "stool", "bed", "sofa", "ottoman", "sink", "toilet", "bath", "basin", "faucet",
               "garbage", "hamper", "pillow", "lamp", "laptop", "television", "plant", "box", "burner",
               "stair", "microwave", "toaster", "coffeemachine", "fridge", "washing", "dryer", "door", "window")
LOOSE_TABLES = ("DiningTable", "CoffeeTable", "SideTable", "Desk", "Dresser", "TVStand", "ShelvingUnit")
VERSION = 7
PLACE_VERSION = 1                                        # higher when places.py builds other places than before


@dataclass
class Spot:
    """A place for the robot and the free surface in front of it."""
    base: np.ndarray          # x, y, z of the robot base
    yaw: float
    height: float             # height of the surface
    ground: float             # height of the floor
    cells: np.ndarray         # (n, 2) free surface points the arm can reach
    margin: np.ndarray        # (n,) distance from each point to the edge of the free surface


def _name(m, kind, i):
    return mujoco.mj_id2name(m, kind, i) or ""


class RoomMap:
    """Height map of a room, saved in the cache folder after the first use."""

    def __init__(self, room: int):
        self.room = room
        f = assets.cache_dir() / (f"place_{room}_v{PLACE_VERSION}.npz" if room >= places.FIRST else f"room_{room}_v{VERSION}.npz")
        if not f.exists():
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.npz")
            np.savez_compressed(tmp, **self._scan())
            tmp.replace(f)
        z = np.load(f)
        self.origin, self.height, self.floor, self.table = z["origin"], z["height"], z["floor"], z["table"]
        self.ground = float(z["ground"])
        self.rest = dict(zip(z["joint_names"].tolist(), np.split(z["joint_qpos"], np.cumsum(z["joint_size"])[:-1])))
        self.stand = ndimage.distance_transform_edt(self.floor) * CELL

    def _scan(self):
        m = mujoco.MjModel.from_xml_path(str(assets.room_xml(self.room))) if self.room < places.FIRST else places.build(self.room).compile()
        d = mujoco.MjData(m)
        for _ in range(500):                              # let the loose objects come to rest
            mujoco.mj_step(m, d)
        info = assets.room_objects(self.room)
        J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
        width = {0: 7, 1: 4, 2: 1, 3: 1}
        names = [_name(m, J, j) for j in range(m.njnt)]
        sizes = [width[int(t)] for t in m.jnt_type]
        qpos = np.concatenate([d.qpos[a:a + w] for a, w in zip(m.jnt_qposadr, sizes)] or [np.zeros(0)])

        def usable(body):                                 # may objects be put on this body?
            if self.room >= places.FIRST:
                return _name(m, B, body).startswith("surface")
            chain, b, loose = "", body, False
            while b:
                chain += _name(m, B, b).lower() + " "
                loose |= m.body_dofnum[b] > 0
                top, b = b, m.body_parentid[b]
            if any(w in chain for w in NOT_A_TABLE):
                return False
            return not loose or info.get(_name(m, B, top), {}).get("category") in LOOSE_TABLES

        ok = [usable(b) for b in range(m.nbody)]
        # An endless ground plane also lies outside the walls, so the size of the room comes from its
        # floor and ceiling, and a point only counts as inside when something is above it.
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for g in range(m.ngeom):
            name = _name(m, B, m.geom_bodyid[g]).lower()
            if ("floor" in name and "lamp" not in name) or "ceiling" in name.replace("ceilinglight", ""):
                R = d.geom_xmat[g].reshape(3, 3)
                mid, half = d.geom_xpos[g] + R @ m.geom_aabb[g, :3], np.abs(R) @ m.geom_aabb[g, 3:]
                lo, hi = np.minimum(lo, (mid - half)[:2]), np.maximum(hi, (mid + half)[:2])
        if not np.isfinite(lo).all():
            raise ValueError(f"room {self.room} has no floor or ceiling")
        n = np.ceil((hi - lo) / CELL).astype(int)
        gid = np.zeros(1, np.int32)
        down, up = np.array([0, 0, -1.0]), np.array([0, 0, 1.0])

        def ray(i, j, z, direction, groups):
            p = np.array([*(lo + (np.array([i, j]) + 0.5) * CELL), z])
            return mujoco.mj_ray(m, d, p, direction, groups, 1, -1, gid)

        low = [1.25 - ray(i, j, 1.25, down, COLLISION) for i in range(0, n[0], 4) for j in range(0, n[1], 4)]
        steps = np.round(np.array([h for h in low if -0.2 < h < 0.35]) / 0.01).astype(int)
        inside_level = [k for k in np.unique(steps) if (steps == k).sum() > 0.1 * len(low)]
        ground = 0.01 * (max(inside_level) if inside_level else 0)          # the real floor lies on the plane
        height, above = np.full(n, -9.0), np.zeros(n)
        table, inside = np.zeros(n, bool), np.zeros(n, bool)
        for i in range(n[0]):
            for j in range(n[1]):
                r_down = ray(i, j, ground + 1.25, down, COLLISION)
                if r_down < 0:
                    continue
                height[i, j], g = ground + 1.25 - r_down, gid[0]
                r = ray(i, j, height[i, j] + 0.01, up, COLLISION)
                above[i, j] = 9.0 if r < 0 else r
                inside[i, j] = ray(i, j, ground + 1.25, up, None) >= 0
                # some physics shapes are invisible or close the hole of a sink: objects would seem to float
                real = abs(ray(i, j, ground + 1.25, down, VISIBLE) - r_down) < 0.01
                table[i, j] = (ok[m.geom_bodyid[g]] and 0.35 < height[i, j] - ground < 1.1
                               and above[i, j] > 0.75 and inside[i, j] and real)
        # rays miss thin things such as knives, so mark everything that is loose with its full outline
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if ok[b] or m.geom_group[g] < 3 or not m.body_dofnum[m.body_rootid[b]]:
                continue
            half = m.geom_aabb[g, 3:]
            u, v = (np.arange(-h, h + 0.01, 0.01) for h in half[:2])
            for w in (-half[2], 0, half[2]):
                pts = np.array([[x, y, w] for x in u for y in v]) + m.geom_aabb[g, :3]
                pts = d.geom_xpos[g] + pts @ d.geom_xmat[g].reshape(3, 3).T
                ij = np.floor((pts[:, :2] - lo) / CELL).astype(int)
                in_map = ((ij >= 0) & (ij < n)).all(1)
                ij, z = ij[in_map], pts[in_map, 2]
                on_top = np.abs(z - height[tuple(ij.T)]) < 0.05
                table[tuple(ij[on_top].T)] = False
        flat = ndimage.maximum_filter(height, 3) - ndimage.minimum_filter(height, 3) < 0.012
        floor = (np.abs(height - ground) < 0.06) & (above > 1.7) & inside
        lab, k = ndimage.label(floor)                     # keep one connected floor: the inside of the room
        if k:
            floor = lab == 1 + np.argmax(ndimage.sum(floor, lab, range(1, k + 1)))
        return dict(origin=lo, ground=ground, height=height, floor=floor, table=table & flat, joint_names=np.array(names),
                    joint_qpos=qpos, joint_size=np.array(sizes, int))

    def free_around(self, xy, on_table=False) -> float:
        """Radius of the free floor (or table) around a point, in metres."""
        free = ndimage.distance_transform_edt(self.table) * CELL if on_table else self.stand
        return float(free[tuple(np.clip(self.cell(xy), 0, np.array(free.shape) - 1))])

    def cell(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / CELL).astype(int)

    def xy(self, ij):
        return self.origin + (np.asarray(ij) + 0.5) * CELL

    def sample_spot(self, rng, tries: int = 400, near_far=(0.36, 0.70), on_table: float = 0.0, space: float = 0.17, wide: bool = False) -> Spot | None:
        """Random robot place next to a free surface, or None when the room has none."""
        stand = np.argwhere(ndimage.distance_transform_edt(self.table) * CELL > 0.08 if on_table else self.stand > space)
        tab = np.argwhere(self.table)
        if not len(stand) or len(tab) < 40:
            return None
        txy, tz = self.xy(tab), self.height[tuple(tab.T)]
        few = 20 if on_table else 45                          # cells of free surface that are enough
        for _ in range(tries):
            b = self.xy(stand[rng.integers(len(stand))])
            r = np.linalg.norm(txy - b, axis=1)
            near = (r > near_far[0]) & (r < near_far[1])
            if near.sum() < few:
                continue
            h = self.height[tuple(((b - self.origin) / CELL).astype(int))] if on_table else tz[near][rng.integers(near.sum())]
            near &= np.abs(tz - h) < 0.012
            to = txy[near] - b
            mid = to.mean(0)
            if near.sum() < few or not on_table and np.linalg.norm(mid) < near_far[0] - 0.06:
                continue
            yaw = rng.uniform(-np.pi, np.pi) if on_table else np.arctan2(mid[1], mid[0])
            off = np.abs((np.arctan2(to[:, 1], to[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            keep = off < np.radians(55)
            if keep.sum() < few:
                continue
            level = self.table & (np.abs(self.height - h) < 0.012)
            margin = ndimage.distance_transform_edt(level) * CELL
            sel = tab[near][keep]
            # base height: a bit below or above the surface, like an arm on its own stand
            z = h + on_table + rng.uniform(-0.01, 0.01) if on_table else \
                max(self.ground + 0.05, h - 0.05 + rng.uniform(*((-0.15, 0.1) if wide else (-0.05, 0.05))))
            return Spot(np.array([*b, z]), float(yaw), float(np.median(tz[near])), float(h) if on_table else self.ground, self.xy(sel), margin[tuple(sel.T)])
        return None
