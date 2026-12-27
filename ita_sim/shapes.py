"""Small building blocks for things made by our own code: round boxes, cylinders, wheels, and Poly Haven models.

A Maker puts shapes on one body of a MuJoCo spec. Every shape can be "solid": then it also gets a simple physics shape.
"""
import json
from functools import lru_cache

import mujoco
import numpy as np

from ita_sim import assets

GEOM = mujoco.mjtGeom
DARK, STEEL, WHITE, SOFT = (0.13, 0.14, 0.16), (0.33, 0.34, 0.37), (0.93, 0.94, 0.95), (0.80, 0.82, 0.84)
RUBBER, ALU, BOLT = (0.05, 0.05, 0.055), (0.74, 0.76, 0.78), (0.72, 0.73, 0.75)
GLOW, ORANGE, YELLOW, RED, GREEN = (0.1, 0.65, 1.0), (0.95, 0.45, 0.08), (0.95, 0.78, 0.08), (0.80, 0.08, 0.07), (0.1, 0.75, 0.3)
SOLID = dict(contype=8, conaffinity=15, group=3, friction=[0.9, 0.9, 0.001], solref=[0.025, 1.0], solimp=[0.998, 0.998, 0.001, 0.5, 2.0])


def places_dir():
    return assets.assets_dir() / "places"


@lru_cache(maxsize=1)
def library() -> dict:
    """The converted Poly Haven models: name -> size, parts."""
    return json.loads((places_dir() / "models.json").read_text())


def yaw_quat(a):
    return [np.cos(a / 2), 0, 0, np.sin(a / 2)]


class Maker:
    def __init__(self, spec, body, prefix=""):
        self.spec, self.body, self.prefix, self.count, self.materials = spec, body, prefix, 0, {}

    def on(self, body):
        """The same maker (and materials) for another body."""
        other = Maker(self.spec, body, self.prefix)
        other.__dict__["materials"], other.root = self.materials, getattr(self, "root", self)
        return other

    def name(self, what):
        root = getattr(self, "root", self)
        root.count += 1
        return f"{self.prefix}{what}_{root.count}"

    # ------------------------------------------------------------ looks
    def paint(self, look, shine=0.4, glow=0.0, mirror=0.0):
        """look: a colour, or ("surface name", metres one picture covers, tint)."""
        if isinstance(look, str):
            return look                                    # already a material
        look = (look[0], look[1], tuple(look[2])) if isinstance(look[0], str) else tuple(min(1.0, float(c)) for c in look)
        key = (look, shine, glow, mirror)
        if key in self.materials:
            return self.materials[key]
        name = self.name("mat")
        if isinstance(look[0], str):
            picture, metres, tint = look
            texture = f"{self.prefix}surface_{picture}"
            if texture not in [t.name for t in self.spec.textures]:
                self.spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(places_dir() / "surfaces" / f"{picture}.png"))
            m = self.spec.add_material(name=name, rgba=[*tint, 1], texrepeat=[1 / metres, 1 / metres], texuniform=True)
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        else:
            m = self.spec.add_material(name=name, rgba=[*look, 1] if len(look) == 3 else look)
        m.specular, m.shininess, m.emission, m.reflectance = shine, 0.5, glow, mirror
        self.materials[key] = name
        return name

    # ------------------------------------------------------------ shapes; sizes are full sizes in metres
    def _geom(self, kind, solid, look, size, pos, quat, what, **more):
        q = [1, 0, 0, 0] if quat is None else quat
        g = self.body.add_geom(type=kind, size=size, pos=pos, quat=q, material=look, contype=0, conaffinity=0, group=0, mass=1e-8, **more)
        g.name = self.name(what)
        if solid:
            self.block(pos, [2 * size[0], 2 * size[0], 2 * size[1]] if kind == GEOM.mjGEOM_CYLINDER else [2 * x for x in size], quat, what)
        return g

    def block(self, pos, size, quat=None, what="part"):
        """Only physics, not to be seen. Tall blocks are cut at 1.2 m: rooms.py looks down from 1.25 m and must not start inside one."""
        x, y, z = pos
        low, high = z - size[2] / 2, z + size[2] / 2
        for a, b in ([(low, 1.2), (1.2, high)] if low < 1.2 < high - 0.01 else [(low, high)]):
            g = self.body.add_geom(type=GEOM.mjGEOM_BOX, size=[size[0] / 2, size[1] / 2, (b - a) / 2], pos=[x, y, (a + b) / 2],
                                   quat=[1, 0, 0, 0] if quat is None else quat, rgba=[0, 1, 0, 1], mass=1e-8, **SOLID)
            g.name = self.name(what + "_solid")

    def box(self, pos, size, look, solid=False, quat=None, what="part", **paint):
        return self._geom(GEOM.mjGEOM_BOX, solid, self.paint(look, **paint), [x / 2 for x in size], pos, quat, what)

    def panel(self, pos, wide, high, look, facing, thick=0.05, solid=True, what="wall", **paint):
        """An upright plate whose picture is not stretched. facing: the direction its front looks, radians about z."""
        q = np.zeros(4)
        c, s = np.cos(facing), np.sin(facing)
        mujoco.mju_mat2Quat(q, np.array([[-s, 0, c], [c, 0, s], [0, 1, 0]], float).ravel())       # x along the wall, y up, z to the front
        if solid:
            self.block(pos, (thick, wide, high), yaw_quat(facing), what)
        return self._geom(GEOM.mjGEOM_BOX, False, self.paint(look, **paint), [wide / 2, high / 2, thick / 2], pos, list(q), what)

    def rod(self, a, b, r, look, solid=False, what="rod", **paint):
        a, b = np.asarray(a, float), np.asarray(b, float)
        way, q = b - a, np.zeros(4)
        long = np.linalg.norm(way)
        mujoco.mju_quatZ2Vec(q, way / long)
        return self._geom(GEOM.mjGEOM_CYLINDER, solid, self.paint(look, **paint), [r, long / 2, 0], (a + b) / 2, list(q), what)

    def ball(self, pos, r, look, **paint):
        return self._geom(GEOM.mjGEOM_SPHERE, False, self.paint(look, **paint), [r, 0, 0], pos, None, "ball")

    def round_box(self, pos, size, r, look, edge=0.012, solid=False, quat=None, what="part", **paint):
        """A box with round upright corners and soft edges."""
        h, points = [x / 2 for x in size], []
        r, edge = min(r, h[0] * 0.98, h[1] * 0.98), min(edge, h[2] * 0.9, r * 0.9)
        for z, d in ((-h[2], edge), (-h[2] + edge, 0), (h[2] - edge, 0), (h[2] - 0.3 * edge, 0.3 * edge), (h[2], edge)):
            for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
                for a in np.radians(np.linspace(a0, a0 + 90, 7)):
                    points.append([sx * (h[0] - r) + (r - d) * np.cos(a), sy * (h[1] - r) + (r - d) * np.sin(a), z])
        return self.hull(pos, points, look, quat, size if solid else None, what, **paint)

    def hull(self, pos, points, look, quat=None, solid=None, what="part", **paint):
        """The outer shape of a set of points."""
        mesh = self.name("mesh")
        self.spec.add_mesh(name=mesh, uservert=np.ravel(points).tolist())
        g = self.body.add_geom(type=GEOM.mjGEOM_MESH, meshname=mesh, pos=pos, quat=[1, 0, 0, 0] if quat is None else quat,
                               material=self.paint(look, **paint), contype=0, conaffinity=0, group=0, mass=1e-8)
        g.name = self.name(what)
        if solid is not None:
            self.block(pos, solid, quat, what)
        return g

    # ------------------------------------------------------------ parts that are used often
    def wheel(self, x, y, r=0.05, top=0.13):
        """A turning wheel with a brake, under a plate at height top."""
        self.rod((x, y - 0.016, r), (x, y + 0.016, r), r, RUBBER)
        self.rod((x, y - 0.018, r), (x, y + 0.018, r), 0.55 * r, ALU)
        for q in (-1, 1):
            self.box((x + 0.008, y + q * 0.023, (r + top) / 2), (0.034, 0.006, top - r), STEEL)
        self.box((x + 0.008, y, top - 0.006), (0.068, 0.068, 0.012), STEEL)
        self.box((x - 0.05, y, r + 0.055), (0.044, 0.032, 0.008), ORANGE)

    def open_box(self, pos, size, look, wall=0.006, solid=True, **paint):
        """A tray or tote: a floor and four walls. pos: middle of its underside."""
        x, y, z = pos
        a, b, h = size
        self.box((x, y, z + wall / 2), (a, b, wall), look, **paint)
        for s in (-1, 1):
            self.box((x + s * (a - wall) / 2, y, z + h / 2), (wall, b, h), look, **paint)
            self.box((x, y + s * (b - wall) / 2, z + h / 2), (a, wall, h), look, **paint)
        if solid:
            self.block((x, y, z + h / 2), size, None, "tote")

    def screen(self, pos, facing, wide=0.5, high=0.3, look=(0.10, 0.28, 0.42), stand=0.12, rng=None):
        """A monitor with some lines on it. pos: the foot, on a table."""
        x, y, z = pos
        c, s = np.cos(facing), np.sin(facing)
        self.box((x, y, z + 0.006), (0.18, 0.18, 0.012), DARK)
        self.box((x - 0.02 * c, y - 0.02 * s, z + stand / 2 + 0.02), (0.03, 0.03, stand + 0.04), DARK)
        mid = np.array([x, y, z + stand + high / 2])
        self.panel(mid, wide, high, DARK, facing, 0.024, solid=False, what="screen")
        front = mid + 0.0135 * np.array([c, s, 0])
        self.panel(front, wide - 0.03, high - 0.03, look, facing, 0.001, solid=False, what="screen", glow=0.5)
        rng = rng or np.random.default_rng(0)
        for k in range(4):
            w, h = rng.uniform(0.2, 0.42) * wide, rng.uniform(0.05, 0.2) * high
            u, v = rng.uniform(-0.25, 0.25) * wide, rng.uniform(-0.35, 0.35) * high
            bright = [(0.75, 0.85, 0.95), (0.2, 0.75, 0.45), (0.95, 0.65, 0.2), (0.35, 0.55, 0.85)][k]
            self.panel(front + 0.001 * np.array([c, s, 0]) + np.array([-s * u, c * u, v]), w, h, bright, facing, 0.001, solid=False, what="screen", glow=0.5)
        self.block(mid, (0.06 + abs(s) * wide, 0.06 + abs(c) * wide, high), None, "screen")

    def model(self, name, pos, yaw=0.0, scale=1.0, solid=True, tint=(1, 1, 1)):
        """A Poly Haven model. pos: middle of its underside."""
        row, q = library()[name], yaw_quat(yaw)
        for i, p in enumerate(row["parts"]):
            mesh, mat = f"{self.prefix}{name}_{i}_{scale:.3f}", f"{self.prefix}{name}_{i}_look"
            if mesh not in [x.name for x in self.spec.meshes]:
                m = self.spec.add_mesh(name=mesh, file=str(places_dir() / "models" / name / p["mesh"]), scale=[scale] * 3)
                m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            if mat not in [x.name for x in self.spec.materials]:
                look = self.spec.add_material(name=mat, rgba=[*(np.array(p["rgba"][:3]) * tint), 1], specular=0.3, shininess=0.4)
                if "picture" in p:
                    self.spec.add_texture(name=mat, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(places_dir() / "models" / name / p["picture"]))
                    look.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = mat
            g = self.body.add_geom(type=GEOM.mjGEOM_MESH, meshname=mesh, material=mat, pos=pos, quat=q, contype=0, conaffinity=0, group=0, mass=1e-8)
            g.name = self.name(name)
        if solid:
            size = np.array(row["size"]) * scale
            self.block((pos[0], pos[1], pos[2] + size[2] / 2), size, q, name)
