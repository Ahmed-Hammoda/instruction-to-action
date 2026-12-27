"""Workplaces where these arms are really used, built by code: ten kinds, thirty versions of each.

The kinds follow real installations; the sources are in REFERENCES.md. All furniture and machines are made here from
simple shapes. The surface pictures and some models (barrels, crates, shelves, tools) are from Poly Haven, CC0.
A place is a room like the house rooms, with a number: 501-530 are the versions of the first kind, 601-630 of the second, ...
The last two digits give the split, as for the houses: 1-20 train, 21-25 val, 26-30 test.
"""
import mujoco
import numpy as np

from ita_sim.shapes import ALU, DARK, GEOM, GLOW, GREEN, ORANGE, RED, RUBBER, SOFT, STEEL, WHITE, YELLOW, Maker, yaw_quat

FIRST = 500
HOUSE = {0: "kitchen", 2: "living room", 3: "bedroom", 4: "bathroom"}         # the downloaded rooms
KINDS = {5: "machine tending", 6: "production line", 7: "assembly bench", 8: "packing station", 9: "test bench",
         10: "chemistry laboratory", 11: "blood laboratory", 12: "hospital room", 13: "coffee kiosk", 14: "classroom", 15: "repair workshop"}
# places with a belt that really moves; only the cases of cases.py use them
LINES = {16: "moving line", 17: "small moving line"}
# the base that suits the place; the steel stand is used where it does not fit
BASE = {5: "stand", 6: "stand", 7: "frame", 8: "mobile", 9: "frame", 10: "mobile", 11: "cabinet", 12: "cabinet", 13: "stand", 14: "frame", 15: "frame"}
FLOORS = dict(factory=["concrete_floor_02", "concrete_floor_worn_001", "garage_floor", "hangar_concrete_floor", "smooth_concrete_floor", "concrete_floor_painted",
                       (0.50, 0.52, 0.53), "scuffed_cement"],
              clean=["floor_tiles_02", "floor_tiles_04", (0.80, 0.80, 0.76), "floor_tiles_08", "interior_tiles", "terrazzo_tiles", (0.70, 0.68, 0.62), (0.62, 0.66, 0.68), (0.74, 0.76, 0.76), (0.48, 0.56, 0.62), (0.58, 0.64, 0.58)],
              warm=["laminate_floor_02", "rectangular_parquet", "diagonal_parquet", "plank_flooring", "plank_flooring_02", "terrazzo_tiles", "worn_tile_floor", "marble_01"])
WALLS = dict(factory=["factory_wall", "corrugated_iron", "corrugated_iron_02", "container_side", "concrete_block_wall", "preconcrete_wall_001", "concrete_slab_wall", "white_bricks",
                      "whitewashed_brick", "painted_brick", "brick_wall_001", "concrete_wall_003", "concrete_wall_004"],
             clean=[(0.93, 0.94, 0.95), (0.90, 0.92, 0.92), (0.86, 0.91, 0.94), (0.88, 0.93, 0.89), (0.95, 0.93, 0.88), (0.84, 0.88, 0.92)],
             warm=["brick_wall_006", "red_brick", "white_bricks", (0.94, 0.90, 0.82), (0.80, 0.86, 0.84), (0.93, 0.93, 0.91), (0.72, 0.78, 0.82), (0.90, 0.82, 0.74)])
PAINTS = [(0.12, 0.30, 0.55), (0.10, 0.42, 0.45), (0.80, 0.35, 0.08), (0.62, 0.10, 0.10), (0.18, 0.42, 0.22), (0.30, 0.33, 0.37), (0.85, 0.66, 0.10), (0.35, 0.20, 0.45)]
NORTH, SOUTH, EAST, WEST = np.pi / 2, -np.pi / 2, 0.0, np.pi


class Place:
    """An empty hall or room. The arm works in the middle, which is called "floor"; in a hall there is more around it."""

    def __init__(self, room: int, style: str, size, work, high):
        self.room, self.rng = room, np.random.default_rng([room, 77])
        self.spec = s = mujoco.MjSpec()
        s.modelname = f"place_{room}"
        s.compiler.degree, s.compiler.balanceinertia = False, True
        s.option.impratio, s.option.noslip_iterations = 10, 4
        s.option.integrator, s.option.cone = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC
        s.option.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        s.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        s.njmax, s.nconmax = 5000, 5000
        s.visual.quality.shadowsize, s.visual.map.znear = 8192, 0.002
        s.stat.extent, s.stat.center = 5.0, [0, 0, 1]
        s.visual.headlight.ambient = [self.rng.uniform(*((0.50, 0.62) if style == "factory" else (0.46, 0.56)))] * 3
        s.visual.headlight.diffuse = [self.rng.uniform(0.28, 0.40)] * 3
        s.visual.headlight.specular = [0.1] * 3
        self.w, self.d, self.high, self.style = *size, high, style
        self.m = Maker(s, s.worldbody.add_body(name="things"))
        self.accent = self.pick(PAINTS)
        self._shell(style, work)

    # ------------------------------------------------------------ choices
    def pick(self, options):
        return options[self.rng.integers(len(options))]

    def r(self, a, b):
        return float(self.rng.uniform(a, b))

    def maybe(self, p=0.5):
        return self.rng.random() < p

    def surface(self, name):
        """A body on which objects may be put."""
        return self.m.on(self.spec.worldbody.add_body(name=f"surface_{name}_{len(self.spec.bodies)}"))

    @staticmethod
    def _cover(look, metres, tint):
        """A picture from Poly Haven, or plain paint."""
        return (look, metres, tint) if isinstance(look, str) else [a * b for a, b in zip(look, tint)]

    # ------------------------------------------------------------ the building
    def _shell(self, style, work):
        w, d, h, m, light = self.w, self.d, self.high, self.m, [self.r(0.85, 1.0)] * 3
        self.floor_look = self._cover(self.pick(FLOORS[style]), self.r(1.8, 2.6) if style == "factory" else self.r(1.1, 1.5), light)
        look = m.paint(self.floor_look, shine=0.3, mirror=0.06 if style != "warm" and self.maybe(0.6) else 0.0)
        middle = m.on(self.spec.worldbody.add_body(name="floor"))
        middle.box((0, 0, -0.05), (*work, 0.1), look)
        middle.block((0, 0, -0.05), (*work, 0.1))
        around = [((0, s * (d + work[1]) / 4), (w, (d - work[1]) / 2)) for s in (-1, 1)] + [((s * (w + work[0]) / 4, 0), ((w - work[0]) / 2, work[1])) for s in (-1, 1)]
        for (x, y), (a, b) in around:
            if a > 0.01 and b > 0.01:
                m.box((x, y, -0.05), (a, b, 0.1), look, solid=True, what="ground")
        m.block((0, 0, h + 0.05), (w, d, 0.1), None, "roof")
        self.wall_look = self._cover(self.pick(WALLS[style]), self.r(1.6, 2.4), [self.r(0.9, 1.0)] * 3)
        for facing, x, y, wide in ((SOUTH, 0, d / 2, w), (NORTH, 0, -d / 2, w), (WEST, w / 2, 0, d), (EAST, -w / 2, 0, d)):
            m.panel((x, y, h / 2), wide, h, self.wall_look, facing)
        if style == "factory":
            m.box((0, 0, h + 0.05), (w, d, 0.1), (0.42, 0.44, 0.47))
            paint = self.pick([(0.75, 0.77, 0.80), (0.20, 0.32, 0.50), (0.55, 0.20, 0.12), (0.30, 0.31, 0.33)])
            for x in np.arange(-w / 2 + 1.2, w / 2, 2.4):                       # beams of the roof
                m.box((x, 0, h - 0.10), (0.14, d, 0.20), paint)
            for x in (-w / 2 + 0.12, w / 2 - 0.12):
                for y in np.arange(-d / 2 + 0.6, d / 2, 2.9):
                    m.box((x, y, h / 2), (0.2, 0.2, h), paint)
            for z, r, col in ((h - 0.45, 0.07, (0.70, 0.72, 0.74)), (h - 0.65, 0.04, RED if self.maybe() else GLOW)):     # pipes
                m.rod((-w / 2, d / 2 - 0.25, z), (w / 2, d / 2 - 0.25, z), r, col)
            for x in np.arange(-w / 2 + 2.4, w / 2 - 1, 2.4):
                for y in (-d / 4, d / 4):                                      # lamps
                    m.rod((x, y, h - 0.55), (x, y, h - 0.35), 0.2, DARK)
                    m.rod((x, y, h - 0.565), (x, y, h - 0.55), 0.18, (1, 1, 0.95), glow=1.0)
            low = self.pick([None, self.accent, (0.35, 0.37, 0.40)])
            if low is not None:                                                # a painted lower part of the walls
                for facing, x, y, wide in ((SOUTH, 0, d / 2 - 0.028, w), (NORTH, 0, -d / 2 + 0.028, w), (WEST, w / 2 - 0.028, 0, d), (EAST, -w / 2 + 0.028, 0, d)):
                    m.panel((x, y, 0.65), wide, 1.3, low, facing, 0.004, solid=False)
        else:
            m.box((0, 0, h + 0.05), (w, d, 0.1), (0.90, 0.90, 0.89))
            for x in np.arange(-w / 2 + 1.0, w / 2, 1.8):
                for y in np.arange(-d / 2 + 1.0, d / 2, 1.8):
                    m.box((x, y, h - 0.004), (1.0, 0.3, 0.008), (1, 1, 0.97), glow=1.0)
            for facing, x, y, wide in ((SOUTH, 0, d / 2 - 0.03, w), (NORTH, 0, -d / 2 + 0.03, w), (WEST, w / 2 - 0.03, 0, d), (EAST, -w / 2 + 0.03, 0, d)):
                m.panel((x, y, 0.05), wide, 0.1, (0.45, 0.46, 0.48) if style == "clean" else (0.92, 0.91, 0.88), facing, 0.012, solid=False)
        # the light shines from below the roof, or the roof would keep it out
        a = self.r(0, 2 * np.pi)
        self.spec.worldbody.add_light(pos=[0.8 * np.cos(a), 0.8 * np.sin(a), h - 0.7], dir=[-0.35 * np.cos(a), -0.35 * np.sin(a), -0.93],
                                      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[self.r(0.45, 0.62)] * 3, specular=[0.2] * 3, castshadow=True)

    def window(self, wall, along, z=1.6, wide=1.4, high=1.1):
        """A window in the wall at the north ("n"), east ("e"), south or west."""
        facing, x, y = dict(n=(SOUTH, along, self.d / 2 - 0.03), s=(NORTH, along, -self.d / 2 + 0.03), e=(WEST, self.w / 2 - 0.03, along), w=(EAST, -self.w / 2 + 0.03, along))[wall]
        out = np.array([np.cos(facing), np.sin(facing), 0])
        p = np.array([x, y, z])
        self.m.panel(p, wide + 0.12, high + 0.12, WHITE, facing, 0.02, solid=False)
        self.m.panel(p + 0.011 * out, wide, high, (0.70, 0.84, 0.95), facing, 0.004, solid=False, glow=0.55)
        for u, v, a, b in ((0, 0, 0.04, high), (0, 0.12 * high, wide, 0.04)):
            self.m.panel(p + 0.016 * out + [-u * out[1], u * out[0], v], a, b, WHITE, facing, 0.01, solid=False)

    def door(self, wall, along, look=None, wide=1.0, high=2.1):
        facing, x, y = dict(n=(SOUTH, along, self.d / 2 - 0.03), s=(NORTH, along, -self.d / 2 + 0.03), e=(WEST, self.w / 2 - 0.03, along), w=(EAST, -self.w / 2 + 0.03, along))[wall]
        out, side = np.array([np.cos(facing), np.sin(facing), 0]), np.array([-np.sin(facing), np.cos(facing), 0])
        p = np.array([x, y, high / 2])
        self.m.panel(p + [0, 0, 0.04], wide + 0.14, high + 0.08, STEEL, facing, 0.02, solid=False)
        self.m.panel(p + 0.014 * out, wide, high, look or self.accent, facing, 0.012, solid=False)
        self.m.panel(p + 0.022 * out + [0, 0, 0.45], 0.30, 0.45, (0.65, 0.80, 0.90), facing, 0.006, solid=False, glow=0.3)
        self.m.box(p + 0.05 * out + side * (0.4 * wide) - [0, 0, 0.05], (0.05 + 0.08 * abs(side[0]), 0.05 + 0.08 * abs(side[1]), 0.025), ALU)

    def sign(self, wall, along, z, wide, high, look, band=None):
        """A plate on the wall, with some lines instead of text."""
        facing, x, y = dict(n=(SOUTH, along, self.d / 2 - 0.035), s=(NORTH, along, -self.d / 2 + 0.035), e=(WEST, self.w / 2 - 0.035, along), w=(EAST, -self.w / 2 + 0.035, along))[wall]
        out, side = np.array([np.cos(facing), np.sin(facing), 0]), np.array([-np.sin(facing), np.cos(facing), 0])
        p = np.array([x, y, z])
        self.m.panel(p, wide, high, look, facing, 0.012, solid=False)
        self.m.panel(p + 0.007 * out + [0, 0, 0.36 * high], wide, 0.2 * high, band or self.accent, facing, 0.003, solid=False)
        for k in range(4):
            q = self.r(0.45, 0.8) * wide
            self.m.panel(p + 0.007 * out + side * (q - 0.84 * wide) / 2 + [0, 0, (0.14 - 0.14 * k) * high], q, 0.045 * high, (0.3, 0.32, 0.35), facing, 0.003, solid=False)

    def tape(self, x0, y0, x1, y1, look=YELLOW, wide=0.06):
        """A painted line on the floor."""
        for a, b, c, e in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
            self.m.box(((a + c) / 2, (b + e) / 2, 0.0008), (abs(c - a) + wide, abs(e - b) + wide, 0.0016), look)

    def by_wall(self, wall, along, name, scale=1.0, gap=0.04, **more):
        """A Poly Haven model with its back at a wall."""
        from ita_sim.shapes import library
        deep = library()[name]["size"][1] * scale / 2 + 0.05 + gap
        x, y, a = dict(n=(along, self.d / 2 - deep, 0), s=(along, -self.d / 2 + deep, np.pi), e=(self.w / 2 - deep, along, -np.pi / 2), w=(-self.w / 2 + deep, along, np.pi / 2))[wall]
        self.m.model(name, (x, y, 0), a, scale, **more)

    # ------------------------------------------------------------ furniture and machines
    def table(self, x, y, wide, deep, high, top=None, legs=ALU, yaw=0.0, under="shelf", name="table"):
        """A work table; returns its maker, placed on the top. The long side is along x (before turning)."""
        body = self.spec.worldbody.add_body(name=f"surface_{name}_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw))
        t, thick = self.m.on(body), 0.036
        t.box((0, 0, high - thick / 2), (wide, deep, thick), top or (0.80, 0.81, 0.82))
        t.box((0, 0, high - thick / 2 - 0.0005), (wide + 0.006, deep + 0.006, thick - 0.006), DARK)
        t.block((0, 0, high - thick / 2), (wide, deep, thick))
        frame = self.m.on(self.spec.worldbody.add_body(name=f"legs_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        for a in (-1, 1):
            for b in (-1, 1):
                frame.box((a * (wide / 2 - 0.05), b * (deep / 2 - 0.05), (high - thick) / 2), (0.05, 0.05, high - thick), legs)
        for b in (-1, 1):
            frame.box((0, b * (deep / 2 - 0.05), high - thick - 0.04), (wide - 0.15, 0.03, 0.06), legs)
        if under == "shelf":
            frame.box((0, 0, 0.22), (wide - 0.12, deep - 0.12, 0.02), SOFT)
            for k in range(self.rng.integers(1, 4)):
                a, h = self.r(0.25, 0.4), self.r(0.12, 0.24)
                frame.box((self.r(-0.35, 0.35) * wide, 0, 0.23 + h / 2), (a, min(0.35, deep - 0.2), h), self.pick([(0.66, 0.50, 0.33), DARK, self.accent]))
        elif under == "drawers":
            for side in (-1, 1):
                frame.box((side * (wide / 2 - 0.27), 0, (high - 0.10) / 2 + 0.02), (0.42, deep - 0.1, high - 0.16), self.accent)
                for k in range(4):
                    z = 0.10 + (high - 0.2) * (k + 0.5) / 4
                    for b in (-1, 1):
                        frame.box((side * (wide / 2 - 0.27), b * (deep / 2 - 0.047), z), (0.39, 0.008, (high - 0.2) / 4 - 0.015), [min(1, 1.25 * c) for c in self.accent])
                        frame.box((side * (wide / 2 - 0.27), b * (deep / 2 - 0.040), z + 0.05), (0.18, 0.012, 0.012), ALU)
        frame.block((0, 0, (high - thick) / 2), (wide, deep, high - thick - 0.002))
        t.high = high
        return t

    def rail(self, t, wide, deep, high, side=1):
        """Behind a work table: two posts, a shelf with small parts boxes, a tool board and a lamp."""
        y = side * (deep / 2 + 0.03)
        extra = self.m.on(self.spec.worldbody.add_body(name=f"rail_{len(self.spec.bodies)}", pos=t.body.pos, quat=t.body.quat))
        for a in (-1, 1):
            extra.box((a * (wide / 2 - 0.03), y, 1.1), (0.045, 0.045, 2.2), ALU)
        extra.block((0, y, 1.1), (wide, 0.05, 2.2))
        extra.box((0, y - side * 0.45, 2.17), (wide - 0.1, 0.14, 0.05), WHITE)
        extra.box((0, y - side * 0.45, 2.143), (wide - 0.16, 0.10, 0.006), (1, 1, 0.97), glow=1.0)
        for a in (-1, 1):
            extra.box((a * (wide / 2 - 0.03), y - side * 0.23, 2.185), (0.04, 0.46, 0.04), ALU)
        board = self.pick([(0.75, 0.77, 0.80), (0.25, 0.33, 0.42), self.accent])
        extra.box((0, y - side * 0.03, high + 0.72), (wide - 0.1, 0.012, 0.42), board)
        for k in range(self.rng.integers(5, 9)):                                 # tools on the board
            u, long = self.r(-0.45, 0.45) * wide, self.r(0.12, 0.26)
            extra.box((u, y - side * 0.045, high + 0.84 - long / 2), (0.014, 0.01, long), ALU)
            extra.box((u, y - side * 0.047, high + 0.84 - 0.95 * long), (0.026, 0.02, 0.4 * long), self.pick([RED, YELLOW, DARK, ORANGE]))
        n, paint = int(wide / 0.17), self.pick([[(0.75, 0.12, 0.10)], [(0.10, 0.30, 0.62)], [YELLOW], [(0.10, 0.30, 0.62), (0.75, 0.12, 0.10), YELLOW, GREEN]])
        for k in range(n):                                                      # boxes for small parts
            u = (k - (n - 1) / 2) * 0.165
            extra.open_box((u, y - side * 0.11, high + 0.36), (0.145, 0.15, 0.085), paint[k % len(paint)], solid=False)
            for _ in range(3):
                extra.ball((u + self.r(-0.04, 0.04), y - side * self.r(0.07, 0.14), high + 0.385), 0.016, self.pick([ALU, (0.7, 0.55, 0.2), DARK]))
        extra.box((0, y - side * 0.10, high + 0.35), (wide - 0.06, 0.18, 0.012), ALU)
        extra.block((0, y - side * 0.10, high + 0.60), (wide, 0.20, 0.50))
        return extra

    def conveyor(self, x, y, long, wide, high, yaw=0.0, rollers=False, clear=0.9):
        """A belt or roller conveyor along x. clear: half length in the middle where nothing lies on it."""
        body = self.spec.worldbody.add_body(name=f"surface_conveyor_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw))
        t = self.m.on(body)
        o = self.m.on(self.spec.worldbody.add_body(name=f"rollers_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        paint = self.pick([ALU, (0.85, 0.86, 0.87), self.accent, STEEL])
        if rollers:                                                             # a thin plate of plastic lies on the rollers in the work zone
            for u in np.arange(-long / 2 + 0.05, long / 2, 0.085):
                o.rod((u, -wide / 2, high - 0.026), (u, wide / 2, high - 0.026), 0.024, ALU)
            if clear > 0:
                t.box((0, 0, high - 0.001), (min(2 * clear, long), wide - 0.02, 0.002), (0.30, 0.32, 0.34))
                t.block((0, 0, high - 0.02), (min(2 * clear, long), wide - 0.02, 0.04))
            o.block((0, 0, high - 0.05), (long, wide, 0.09))
        else:
            belt = self.pick([(0.10, 0.11, 0.12), (0.13, 0.20, 0.17), (0.16, 0.30, 0.42), (0.72, 0.73, 0.72)])
            t.box((0, 0, high - 0.03), (long, wide, 0.06), belt, shine=0.2)
            t.block((0, 0, high - 0.03), (long, wide, 0.06))
            for a in (-1, 1):
                o.rod((a * long / 2, -wide / 2, high - 0.03), (a * long / 2, wide / 2, high - 0.03), 0.03, belt)
        up = self.pick([0.012, 0.03])
        for s in (-1, 1):
            o.box((0, s * (wide / 2 + 0.02), high - 0.05 + up / 2), (long, 0.035, 0.10 + up), paint)
            o.box((0, s * (wide / 2 + 0.0385), high - 0.05), (long, 0.003, 0.018), DARK)
            o.block((0, s * (wide / 2 + 0.02), high - 0.05 + up / 2), (long, 0.035, 0.10 + up))
        for u in np.linspace(-long / 2 + 0.25, long / 2 - 0.25, max(2, round(long / 1.2))):
            for s in (-1, 1):
                o.box((u, s * (wide / 2 + 0.01), (high - 0.1) / 2), (0.05, 0.04, high - 0.1), paint)
                o.rod((u, s * (wide / 2 + 0.01), 0), (u, s * (wide / 2 + 0.01), 0.02), 0.045, DARK)
            o.box((u, 0, 0.28), (0.04, wide, 0.04), paint)
        o.box((0.36 * long, 0, high - 0.17), (0.28, 0.20, 0.16), self.pick([STEEL, (0.10, 0.30, 0.55)]))                   # the motor
        o.block((0, 0, (high - 0.1) / 2), (long, wide, high - 0.1))
        s = self.pick([-1, 1])                                                  # emergency stop
        o.box((-0.3 * long, s * (wide / 2 + 0.06), high - 0.07), (0.07, 0.05, 0.07), YELLOW)
        o.rod((-0.3 * long, s * (wide / 2 + 0.085), high - 0.07), (-0.3 * long, s * (wide / 2 + 0.115), high - 0.07), 0.02, RED)
        for u in (-clear, clear):                                                # light sensors
            o.box((u, wide / 2 + 0.05, high + 0.04), (0.02, 0.02, 0.14), ALU)
            o.box((u, wide / 2 + 0.05, high + 0.09), (0.03, 0.035, 0.04), ORANGE)
        o.high = high
        return o

    def moving_belt(self, y, high, wide, k=1.0, floor=0.0):
        """A belt along x that really moves (scene.py turns it), with a tunnel at each end, where things come from and go to.
        k: size, 1 for the big arms. floor: height of what it stands on. Things go round: from the end of one tunnel back into the other."""
        half, deep, top = 1.15 * k, 0.5 * k, high + 0.004
        belt = self.spec.worldbody.add_body(name="surface_moving_belt", pos=[0, y, top])
        belt.add_joint(name="belt", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], armature=1e5)
        belt.gravcomp = 1
        look = self.pick([(0.10, 0.11, 0.12), (0.10, 0.24, 0.17), (0.12, 0.27, 0.40), (0.60, 0.62, 0.62), (0.20, 0.21, 0.24)])
        g = belt.add_geom(type=GEOM.mjGEOM_BOX, size=[half + deep, wide / 2 - 0.004, 0.01], pos=[0, 0, -0.01], material=self.m.paint(look, shine=0.15), contype=0, conaffinity=1,
                          group=0, mass=1, friction=[0.9, 0.015, 0.002])
        g.name = "belt"
        far, light = 2 * (half + deep) / 16, [min(1, 1.9 * c + 0.10) for c in look]
        for i in range(16):                                                     # seams, so that one sees it move
            g = belt.add_geom(type=GEOM.mjGEOM_BOX, size=[0.004 * k, wide / 2 - 0.004, 0.0003], pos=[(i - 7.5) * far, 0, 0.0001], material=self.m.paint(light), contype=0, conaffinity=0, group=0, mass=1e-6)
            g.name = f"seam_{i}"
        o = self.m.on(self.spec.worldbody.add_body(name="tunnels", pos=[0, y, 0]))
        skin, tall = self.pick([WHITE, SOFT, self.accent, (0.30, 0.33, 0.37)]), 0.36 * k
        for s in (-1, 1):
            x = s * (half + deep / 2)
            for q in (-1, 1):
                o.box((x, q * (wide / 2 + 0.05 * k), (floor + high + tall) / 2), (deep, 0.03 * k, high + tall - floor), skin)
            o.box((x, 0, high + tall), (deep + 0.02 * k, wide + 0.16 * k, 0.04 * k), skin)
            for u, strip in ((s * half, 0.7), (s * (half + deep), 0.2)):         # a curtain of rubber strips at both ends
                o.box((u, 0, high + 0.72 * tall), (0.006, wide + 0.08 * k, 0.56 * tall), DARK)
                n = 9
                for i in range(n):
                    v = (i - (n - 1) / 2) * (wide + 0.06 * k) / n
                    o.box((u - s * 0.004 * (i % 2), v, high + 0.26 * tall), (0.004, (wide + 0.05 * k) / n, 0.48 * tall), [c * strip for c in (0.35, 0.37, 0.40)])
            o.box((x, -wide / 2 - 0.067 * k, high + 0.5 * tall), (0.6 * deep, 0.004, 0.25 * tall), self.accent)
            o.block((x, 0, high + tall / 2 + 0.05), (deep, wide + 0.14 * k, tall - 0.06))
        self.light_tower(o, half + 0.4 * deep, 0, high + tall + 0.02 * k) if k == 1 else None
        self.belt = dict(y=y, top=top, wide=wide, half=half, turn=half + 0.6 * deep, k=k)

    def on_belt(self, o, long, wide, clear, what):
        """Goods on the parts of a belt where the arm does not work."""
        u = clear + 0.3
        while u < long / 2 - 0.2:
            for s in (-1, 1):
                if self.maybe(0.75):
                    what(o, s * u + self.r(-0.05, 0.05), self.r(-0.1, 0.1) * wide)
            u += self.r(0.45, 0.65)

    def carton(self, o, x, y, z, size=None, solid=True):
        a, b, h = size or (self.r(0.22, 0.38), self.r(0.18, 0.30), self.r(0.12, 0.26))
        brown, q = [c * self.r(0.85, 1.1) for c in (0.68, 0.51, 0.33)], yaw_quat(self.r(-0.12, 0.12))
        o.box((x, y, z + h / 2), (a, b, h), brown, quat=q, shine=0.05)
        o.box((x, y, z + h / 2), (a + 0.002, 0.05, h + 0.002), (0.80, 0.68, 0.48), quat=q)
        o.box((x + 0.2 * a, y, z + 0.6 * h), (0.09, b + 0.003, 0.06), WHITE, quat=q)
        if solid:
            o.block((x, y, z + h / 2), (a, b, h), q)

    def pallet(self, x, y, yaw=0.0, layers=None):
        o = self.m.on(self.spec.worldbody.add_body(name=f"pallet_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        wood = (0.66, 0.50, 0.32)
        for v in (-0.35, 0, 0.35):
            o.box((0, v, 0.06), (1.2, 0.09, 0.08), wood)
        for u in np.linspace(-0.55, 0.55, 7):
            o.box((u, 0, 0.115), (0.11, 0.8, 0.02), [c * self.r(0.9, 1.1) for c in wood])
        n = self.rng.integers(1, 5) if layers is None else layers
        for k in range(n):
            for u in (-0.3, 0.3):
                for v in (-0.2, 0.2):
                    if k < n - 1 or self.maybe(0.7):
                        self.carton(o, u, v, 0.126 + 0.26 * k, (0.57, 0.37, 0.255), solid=False)
        o.block((0, 0, 0.065 + 0.13 * n), (1.2, 0.8, 0.13 + 0.26 * n))

    def rack(self, x, y, yaw=0.0, wide=2.4, deep=0.9, high=2.9):
        """A high steel rack with cartons and coloured totes."""
        o = self.m.on(self.spec.worldbody.add_body(name=f"rack_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        post, beam = self.pick([((0.10, 0.25, 0.55), ORANGE), ((0.45, 0.47, 0.50), YELLOW), ((0.12, 0.35, 0.22), ORANGE)])
        for a in (-1, 1):
            for b in (-1, 1):
                o.box((a * wide / 2, b * deep / 2, high / 2), (0.08, 0.06, high), post)
            for z in np.arange(0.3, high, 0.6):
                o.box((a * wide / 2, 0, z), (0.03, deep, 0.03), post)
        tote = self.pick([(0.10, 0.30, 0.62), (0.70, 0.12, 0.10), (0.35, 0.37, 0.40), (0.15, 0.45, 0.25)])
        for z in np.arange(0.15, high - 0.3, 0.72):
            for b in (-1, 1):
                o.box((0, b * deep / 2, z), (wide, 0.05, 0.10), beam)
            o.box((0, 0, z + 0.055), (wide - 0.05, deep, 0.012), SOFT)
            u = -wide / 2 + 0.32
            while u < wide / 2 - 0.25:
                if self.maybe(0.85):
                    if self.maybe(0.5):
                        self.carton(o, u, 0, z + 0.06, (self.r(0.35, 0.5), self.r(0.4, 0.7), self.r(0.25, 0.5)), solid=False)
                    else:
                        o.open_box((u, 0, z + 0.06), (0.40, 0.60, self.pick([0.22, 0.32])), tote, 0.012, solid=False)
                u += 0.55
        o.block((0, 0, high / 2), (wide + 0.08, deep + 0.06, high))

    def fence(self, x0, y0, x1, y1, high=2.0):
        """A safety fence: yellow posts and a dark grid."""
        a, b = np.array([x0, y0]), np.array([x1, y1])
        long, m = np.linalg.norm(b - a), self.m
        n, q = max(1, round(long / 1.2)), yaw_quat(np.arctan2(*(b - a)[::-1]))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            m.box((*p, high / 2), (0.06, 0.06, high), YELLOW, quat=q)
        mid = (a + b) / 2
        for z in np.linspace(0.15, high - 0.05, 12):
            m.box((*mid, z), (long, 0.008, 0.008), DARK, quat=q)
        for k in range(1, int(long / 0.12)):
            m.box((*(a + (b - a) * k * 0.12 / long), high / 2 + 0.05), (0.005, 0.005, high - 0.2), DARK, quat=q)
        m.block((*mid, high / 2), (long, 0.06, high), q)

    def light_tower(self, o, x, y, z):
        o.rod((x, y, z), (x, y, z + 0.12), 0.012, ALU)
        lit = self.rng.integers(3)
        for k, c in enumerate((GREEN, YELLOW, RED)):
            o.rod((x, y, z + 0.12 + 0.065 * k), (x, y, z + 0.182 + 0.065 * k), 0.032, c if k == lit else [0.45 * v + 0.1 for v in c], glow=0.9 if k == lit else 0.0)

    def cnc(self, x, y, yaw, wide=2.0, deep=1.5, high=2.05):
        """A closed milling machine. Its front with the door looks along -y before turning."""
        o = self.m.on(self.spec.worldbody.add_body(name=f"machine_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        shell, dark, f = self.pick([WHITE, SOFT, (0.88, 0.88, 0.84)]), self.pick([DARK, STEEL, self.accent]), -deep / 2
        o.box((0, 0.05, 0.42), (wide, deep - 0.1, 0.84), dark)
        o.box((0, 0.35, 0.84 + (high - 0.84) / 2), (wide, deep - 0.7, high - 0.84), shell)
        o.round_box((0, 0, high - 0.12), (wide, deep, 0.24), 0.08, shell)
        o.box((0, f + 0.06, 0.40), (wide - 0.1, 0.12, 0.80), shell)
        left, right = -0.36 * wide, 0.20 * wide                                    # the opening, with the work room behind it
        o.box(((-wide / 2 + left) / 2, f + 0.35, 0.84 + (high - 1.0) / 2), (left + wide / 2, 0.70, high - 1.0), shell)
        o.box(((right + wide / 2) / 2, f + 0.35, 0.84 + (high - 1.0) / 2), (wide / 2 - right, 0.70, high - 1.0), shell)
        mid = (left + right) / 2
        o.box((mid, f + 0.40, 0.83), (right - left, 0.76, 0.02), ALU)
        o.box((mid, f + 0.42, 0.90), (0.5, 0.3, 0.10), STEEL)                    # table with vice, spindle above it
        o.box((mid, f + 0.42, 0.98), (0.16, 0.12, 0.07), (0.20, 0.35, 0.55))
        o.rod((mid, f + 0.42, 1.28), (mid, f + 0.42, 1.75), 0.10, ALU)
        o.rod((mid, f + 0.42, 1.16), (mid, f + 0.42, 1.28), 0.03, STEEL)
        open_by = self.r(0.55, 0.95) * (right - left)                             # a sliding door, partly open
        o.box((mid - open_by, f - 0.015, 1.33), (right - left, 0.03, 0.98), shell)
        o.box((mid - open_by, f - 0.032, 1.38), (0.66 * (right - left), 0.006, 0.62), (0.12, 0.17, 0.22), shine=0.9)
        o.box((mid - open_by + 0.43 * (right - left), f - 0.05, 1.30), (0.025, 0.04, 0.34), ALU)
        p = (right + wide / 2) / 2
        o.round_box((p, f - 0.05, 1.38), (0.36, 0.10, 0.52), 0.03, dark)          # control panel
        o.box((p, f - 0.102, 1.50), (0.28, 0.006, 0.19), (0.12, 0.35, 0.50), glow=0.6)
        for i in range(5):
            for j in range(3):
                o.box((p - 0.11 + 0.055 * i, f - 0.103, 1.34 - 0.045 * j), (0.035, 0.008, 0.028), self.pick([SOFT, SOFT, ALU, ORANGE, GREEN]))
        o.rod((p + 0.1, f - 0.10, 1.18), (p + 0.1, f - 0.135, 1.18), 0.022, RED)
        o.box((0, f - 0.001, 0.72), (wide - 0.1, 0.006, 0.07), self.accent)
        self.light_tower(o, 0.4 * wide, 0.2, high)
        o.block((0, 0.35, high / 2), (wide, deep - 0.7, high))
        o.block((0, f + 0.35, 0.42), (wide, 0.72, 0.84))
        o.block(((-wide / 2 + left) / 2, f + 0.33, high / 2 + 0.4), (left + wide / 2, 0.76, high - 0.8))
        o.block(((right + wide / 2) / 2, f + 0.30, high / 2 + 0.4), (wide / 2 - right, 0.84, high - 0.8))
        o.block((0, f + 0.35, high - 0.12), (wide, 0.72, 0.24))

    def cupboard(self, x, y, yaw, wide=1.0, deep=0.45, high=1.95, look=WHITE, glass=False):
        o = self.m.on(self.spec.worldbody.add_body(name=f"cupboard_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        o.box((0, 0, high / 2), (wide, deep, high), look)
        for s in (-1, 1):
            o.box((s * wide / 4, -deep / 2 - 0.006, high / 2), (wide / 2 - 0.012, 0.012, high - 0.05), (0.55, 0.70, 0.78) if glass else [0.95 * c for c in look], shine=0.9 if glass else 0.3)
            o.rod((s * 0.035, -deep / 2 - 0.03, 0.45 * high), (s * 0.035, -deep / 2 - 0.03, 0.62 * high), 0.007, ALU)
        if glass:
            for z in np.linspace(0.3, high - 0.35, 5):
                for u in np.arange(-0.42 * wide, 0.43 * wide, 0.09):
                    h = self.r(0.08, 0.2)
                    o.box((u, -deep / 2 - 0.013, z + h / 2), (0.055, 0.003, h), self.pick([WHITE, (0.55, 0.30, 0.10), (0.2, 0.4, 0.7), GREEN, SOFT]))
                o.box((0, -deep / 2 - 0.013, z), (wide - 0.05, 0.003, 0.012), ALU)
        o.block((0, 0, high / 2), (wide, deep, high))

    def stool(self, x, y, high=0.55):
        seat = self.pick([DARK, self.accent])
        self.m.rod((x, y, high - 0.05), (x, y, high), 0.18, seat)
        self.m.rod((x, y, 0.07), (x, y, high - 0.05), 0.025, ALU)
        for k in range(5):
            a = 2 * np.pi * k / 5
            self.m.rod((x, y, 0.08), (x + 0.24 * np.cos(a), y + 0.24 * np.sin(a), 0.045), 0.014, DARK)
            self.m.ball((x + 0.24 * np.cos(a), y + 0.24 * np.sin(a), 0.026), 0.026, RUBBER)
        self.m.block((x, y, high / 2), (0.46, 0.46, high))

    def chair(self, x, y, yaw):
        self.m.model("SchoolChair_01", (x, y, 0), yaw)

    def bin(self, x, y, look=None):
        self.m.rod((x, y, 0), (x, y, 0.55), 0.17, look or self.pick([DARK, (0.2, 0.4, 0.7), GREEN, YELLOW]), solid=True)
        self.m.rod((x, y, 0.55), (x, y, 0.57), 0.178, DARK)

    def goods(self, corners, names, scale=1.0):
        """Some models at free places near the walls. corners: [(x, y, yaw)]"""
        order = self.rng.permutation(len(corners))
        for k, name in zip(order, names):
            x, y, a = corners[k]
            self.m.model(name, (x + self.r(-0.08, 0.08), y + self.r(-0.08, 0.08), 0), a + self.r(-0.15, 0.15), scale)

    # small laboratory things; o: a maker, z: the height of the table
    def bottles(self, o, x0, x1, y, z, n=8):
        """Reagent bottles with coloured caps in a row."""
        for u in np.linspace(x0, x1, n):
            r, h = self.r(0.022, 0.04), self.r(0.10, 0.2)
            o.rod((u, y, z), (u, y, z + h), r, self.pick([(0.42, 0.20, 0.06), (0.75, 0.85, 0.88), (0.85, 0.87, 0.88), (0.25, 0.45, 0.70)]), shine=0.8)
            o.rod((u, y, z + h), (u, y, z + h + 0.03), 0.6 * r, self.pick([(0.1, 0.35, 0.75), RED, DARK, GREEN, YELLOW]))

    def vials(self, o, x, y, z, nx=6, ny=4, tint=None):
        """A rack with small tubes."""
        o.box((x, y, z + 0.02), (nx * 0.024 + 0.02, ny * 0.024 + 0.02, 0.04), self.pick([ALU, (0.2, 0.45, 0.75), (0.85, 0.5, 0.15), WHITE]))
        cap = tint or self.pick([WHITE, RED, (0.45, 0.2, 0.6), (0.15, 0.4, 0.75), GREEN])
        for i in range(nx):
            for j in range(ny):
                p = (x + (i - (nx - 1) / 2) * 0.024, y + (j - (ny - 1) / 2) * 0.024)
                o.rod((*p, z + 0.04), (*p, z + 0.075), 0.008, (0.80, 0.85, 0.88), shine=0.8)
                o.rod((*p, z + 0.075), (*p, z + 0.088), 0.009, cap)
        o.block((x, y, z + 0.045), (nx * 0.024 + 0.02, ny * 0.024 + 0.02, 0.09))

    def hotplate(self, o, x, y, z):
        o.round_box((x, y, z + 0.045), (0.18, 0.26, 0.09), 0.02, WHITE)
        o.box((x, y + 0.03, z + 0.095), (0.16, 0.16, 0.012), (0.85, 0.86, 0.87))
        o.box((x, y - 0.131, z + 0.05), (0.07, 0.003, 0.03), (0.1, 0.3, 0.2), glow=0.6)
        for s in (-1, 1):
            o.rod((x + s * 0.06, y - 0.13, z + 0.045), (x + s * 0.06, y - 0.145, z + 0.045), 0.013, DARK)
        r = self.r(0.035, 0.055)
        o.rod((x, y + 0.03, z + 0.101), (x, y + 0.03, z + 0.16), r, self.pick([(0.35, 0.60, 0.85), (0.90, 0.55, 0.20), (0.55, 0.80, 0.55), (0.75, 0.45, 0.70)]), shine=0.9)
        o.block((x, y, z + 0.08), (0.18, 0.28, 0.16))

    def balance(self, o, x, y, z):
        o.round_box((x, y, z + 0.035), (0.21, 0.32, 0.07), 0.02, SOFT)
        o.rod((x, y + 0.05, z + 0.07), (x, y + 0.05, z + 0.08), 0.045, ALU)
        for a, b in ((-0.095, -0.045), (0.095, -0.045), (-0.095, 0.145), (0.095, 0.145)):
            o.box((x + a, y + b, z + 0.18), (0.01, 0.01, 0.22), ALU)
        o.box((x, y + 0.05, z + 0.295), (0.20, 0.20, 0.012), ALU)
        o.box((x, y - 0.12, z + 0.074), (0.13, 0.05, 0.01), (0.12, 0.30, 0.22), glow=0.6)
        o.block((x, y, z + 0.15), (0.21, 0.32, 0.30))

    def centrifuge(self, o, x, y, z, big=False):
        k = 1.5 if big else 1.0
        o.round_box((x, y, z + 0.11 * k), (0.30 * k, 0.36 * k, 0.22 * k), 0.05 * k, self.pick([WHITE, SOFT, (0.82, 0.86, 0.90)]), edge=0.03)
        o.rod((x, y + 0.03 * k, z + 0.22 * k), (x, y + 0.03 * k, z + 0.25 * k), 0.12 * k, self.pick([STEEL, (0.20, 0.40, 0.60)]))
        o.box((x, y - 0.181 * k, z + 0.12 * k), (0.16 * k, 0.004, 0.06 * k), DARK)
        o.box((x - 0.02 * k, y - 0.184 * k, z + 0.12 * k), (0.09 * k, 0.003, 0.04 * k), (0.15, 0.55, 0.75), glow=0.7)
        o.block((x, y, z + 0.125 * k), (0.30 * k, 0.37 * k, 0.25 * k))

    def analyser(self, x, y, yaw, wide=1.5, deep=0.8, high=1.35):
        """A big closed laboratory machine that stands on the floor."""
        o = self.m.on(self.spec.worldbody.add_body(name=f"analyser_{len(self.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
        o.round_box((0, 0, 0.45), (wide, deep, 0.86), 0.05, WHITE)
        o.round_box((0, 0.08, 0.88 + (high - 0.88) / 2), (wide, deep - 0.16, high - 0.88), 0.05, SOFT, edge=0.03)
        o.box((-0.12 * wide, -deep / 2 + 0.16 - 0.004, 0.88 + 0.52 * (high - 0.88)), (0.55 * wide, 0.012, 0.6 * (high - 0.88)), (0.18, 0.26, 0.33), shine=0.9)
        o.box((0, -deep / 2 - 0.002, 0.70), (wide - 0.1, 0.006, 0.05), self.accent)
        for s in (-1, 1):
            o.box((s * wide / 4, -deep / 2 - 0.002, 0.36), (wide / 2 - 0.05, 0.006, 0.5), (0.88, 0.90, 0.92))
        o.panel((0.36 * wide, -deep / 2 + 0.10, high - 0.02), 0.32, 0.22, DARK, SOUTH, 0.03, solid=False)
        o.panel((0.36 * wide, -deep / 2 + 0.084, high - 0.02), 0.29, 0.19, (0.15, 0.45, 0.60), SOUTH, 0.002, solid=False, glow=0.6)
        o.block((0, 0, 0.45), (wide, deep, 0.9))
        o.block((0, 0.08, 0.9 + (high - 0.9) / 2), (wide, deep - 0.16, high - 0.9))


# ---------------------------------------------------------------- the ten kinds
def _hall(room, work=(5.2, 4.6)):
    rng = np.random.default_rng([room, 78])
    return Place(room, "factory", (rng.uniform(10, 13), rng.uniform(8.5, 10.5)), work, rng.uniform(4.2, 5.4))


def _factory_things(p, corners):
    names = ["Barrel_01", "Barrel_02", "barrel_03", "hand_truck", "tool_cart", "industrial_storage_cart", "old_military_compressor", "portable_welding_cart", "portable_generator",
             "metal_jerrycan", "propane_tank", "utility_box_01", "utility_box_02", "industrial_pastic_container", "plastic_container", "wooden_crate_01", "old_drill_press",
             "steel_frame_shelves_02", "worn_metal_rack", "ladder_sectioned_01", "WetFloorSign_01"]
    p.goods(corners, list(p.rng.choice(names, len(corners), replace=False)))
    p.by_wall("e", p.r(-1, 1), "korean_fire_extinguisher_01")
    p.sign("n", p.r(-3, 3), 2.2, 1.2, 0.8, WHITE)


def _parts(p, o, x, y, z, nx=4, ny=3):
    """A tray with turned metal parts."""
    look, round_ = p.pick([ALU, (0.70, 0.56, 0.25), (0.45, 0.47, 0.50)]), p.maybe()
    o.open_box((x, y, z), (nx * 0.07 + 0.03, ny * 0.07 + 0.03, 0.035), p.pick([DARK, (0.10, 0.30, 0.62), SOFT]))
    for i in range(nx):
        for j in range(ny):
            if p.maybe(0.85):
                q = (x + (i - (nx - 1) / 2) * 0.07, y + (j - (ny - 1) / 2) * 0.07)
                o.rod((*q, z + 0.006), (*q, z + 0.05), 0.024, look) if round_ else o.box((*q, z + 0.03), (0.045, 0.045, 0.045), look)


def machine_tending(room):
    p = _hall(room)
    y = p.r(1.7, 1.95)
    p.cnc(p.r(-0.3, 0.3), y, 0, p.r(1.8, 2.3))
    if p.maybe(0.8):
        p.cnc(p.pick([-1, 1]) * p.r(3.4, 3.9), y + 0.8, 0)
    s = p.pick([-1, 1])
    wide, deep, high = p.r(1.1, 1.5), p.r(0.65, 0.8), p.r(0.78, 0.98)
    look = p.pick([(0.78, 0.79, 0.80), ("metal_plate_02", 0.8, [0.9] * 3), (0.25, 0.27, 0.30), ("brown_planks_03", 1.0, [1] * 3)])
    t = p.table(s * p.r(0.7, 0.95), p.r(-0.45, -0.25), wide, deep, high, look, p.accent, under=p.pick(["drawers", "shelf"]))
    _parts(p, t, -s * (wide / 2 - 0.19), 0.12, high)
    if p.maybe():
        t.model("bench_vice_01", (s * (wide / 2 - 0.13), deep / 2 - 0.21, high), p.r(-0.3, 0.3), 0.8)
    t = p.table(-s * p.r(1.25, 1.5), p.r(-0.6, 0.0), p.r(0.8, 1.0), 0.7, high + p.r(-0.05, 0.05), look, p.accent, yaw=np.pi / 2 if p.maybe() else 0.0)
    p.tape(-2.4, -1.6, 2.4, 0.75)
    if p.maybe(0.6):
        p.fence(-s * 2.75, -1.2, -s * 2.75, 2.2)
    p.pallet(s * 3.3, p.r(-1.8, -0.8), np.pi / 2)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    p.by_wall(p.pick("ew"), 2.0, "metal_office_desk" if p.maybe(0.3) else "steel_frame_shelves_03")
    _factory_things(p, [(-x, -d, 0), (x, -d, 0), (-x, 0.4, np.pi / 2), (-2.2, -d, np.pi), (2.0, -d, np.pi), (0, -d, np.pi)])
    p.door("s", p.r(1, 3), wide=1.1)
    return p


def _product(p):
    """One kind of product for a whole line."""
    kind, look = p.rng.integers(5), p.pick([ALU, STEEL, p.accent, WHITE, (0.15, 0.40, 0.25)])

    def put(o, x, y):
        z = o.high
        if kind == 0:                                                           # a gearbox housing
            o.box((x, y, z + 0.07), (0.24, 0.18, 0.14), look)
            o.rod((x, y - 0.12, z + 0.08), (x, y + 0.12, z + 0.08), 0.045, ALU)
            for a in (-0.09, 0.09):
                o.rod((x + a, y, z + 0.14), (x + a, y, z + 0.16), 0.014, STEEL)
        elif kind == 1:                                                         # an electronic device in a frame
            o.box((x, y, z + 0.012), (0.30, 0.24, 0.024), DARK)
            o.box((x, y, z + 0.032), (0.24, 0.18, 0.016), (0.05, 0.35, 0.18))
            for a, b in ((-0.06, 0.03), (0.05, -0.04), (0.07, 0.05), (-0.04, -0.05)):
                o.box((x + a, y + b, z + 0.045), (0.035, 0.03, 0.012), DARK)
        elif kind == 2:                                                         # a motor
            o.rod((x - 0.11, y, z + 0.075), (x + 0.09, y, z + 0.075), 0.07, look)
            o.rod((x + 0.09, y, z + 0.075), (x + 0.16, y, z + 0.075), 0.014, ALU)
            o.box((x - 0.02, y, z + 0.012), (0.16, 0.15, 0.024), DARK)
            o.box((x - 0.03, y, z + 0.15), (0.09, 0.07, 0.04), DARK)
        elif kind == 3:
            p.carton(o, x, y, z, solid=False)
        else:                                                                   # a tote with parts
            o.open_box((x, y, z), (0.36, 0.26, 0.14), look, 0.008, solid=False)
            for _ in range(8):
                o.ball((x + p.r(-0.13, 0.13), y + p.r(-0.09, 0.09), z + 0.05), 0.03, ALU)
        o.block((x, y, z + 0.08), (0.36, 0.26, 0.16))
    return put


def production_line(room):
    p = _hall(room, (5.6, 4.4))
    high, wide, put = p.r(0.78, 0.98), p.r(0.45, 0.65), _product(p)
    long = p.w - 1.0
    o = p.conveyor(0, p.r(-0.15, 0.25), long, wide, high, rollers=p.maybe(0.35), clear=1.05)
    p.on_belt(o, long, wide, 1.05, put)
    y2 = p.r(1.9, 2.15)
    o = p.conveyor(0, y2, long, wide, high, rollers=p.maybe(0.35), clear=0.0)
    p.on_belt(o, long, wide, 0.0, put)
    for s in (-1, 1):                                                           # closed stations at both ends of the work zone
        if p.maybe(0.75):
            x, look = s * p.r(3.4, 3.9), p.pick([WHITE, SOFT, p.accent])
            b = p.m.on(p.spec.worldbody.add_body(name=f"station_{s}"))
            for a in (-0.5, 0.5):
                for c in (-0.55, 0.55):
                    b.box((x + a, c, 1.05), (0.06, 0.06, 2.1), look)
            b.round_box((x, 0, 1.95), (1.15, 1.25, 0.35), 0.05, look)
            b.box((x, 0.53, 1.35), (1.0, 0.012, 0.85), (0.30, 0.42, 0.50), shine=0.9)
            b.box((x, -0.56, 1.95), (0.5, 0.01, 0.2), (0.12, 0.35, 0.50), glow=0.6)
            p.light_tower(b, x + 0.4, 0.4, 2.12)
            b.block((x, 0, 1.75), (1.15, 1.25, 0.75))
    if p.maybe(0.8):
        t = p.table(p.pick([-1, 1]) * p.r(1.3, 1.6), -1.75, 1.1, 0.6, high + p.r(-0.08, 0.04), None, p.accent)
        _parts(p, t, p.pick([-1, 1]) * 0.35, 0.05, t.high)
    p.fence(-p.w / 2 + 0.6, y2 + 0.85, p.w / 2 - 0.6, y2 + 0.85)
    p.tape(-3.0, -1.25, 3.0, 1.35)
    for x in (-3.2, 0.0, 3.2):
        if p.maybe(0.8) and p.d / 2 - y2 > 2.0:
            p.rack(x, p.d / 2 - 0.65)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    _factory_things(p, [(-x, -d, 0), (x, -d, 0), (-2.4, -d, np.pi), (2.4, -d, np.pi), (0, -d, np.pi)])
    p.door("s", p.r(-1.5, 1.5), wide=1.1)
    return p


def moving_line(room):
    """A packing line: equal parts come out of a tunnel in a row, and beside the arm stands a box for them."""
    p = _hall(room, (5.6, 4.4))
    high, wide, y, put = p.r(0.80, 0.94), p.r(0.34, 0.44), p.r(0.15, 0.35), _product(p)
    long = p.w - 1.0
    o = p.conveyor(0, y, long, wide, high, clear=1.05)
    u = 2.1
    while u < long / 2 - 0.2:                                                   # finished goods, outside of the tunnels
        for s in (-1, 1):
            if p.maybe(0.8):
                put(o, s * u, 0.0)
        u += p.r(0.5, 0.7)
    p.moving_belt(y, high, wide)
    p.arm = (0.0, y - wide / 2 - p.r(0.29, 0.32))                                # where the arm stands
    s, z = p.pick([-1, 1]), high - p.r(0.02, 0.10)
    p.side = s
    t = p.table(s * 0.60, p.arm[1] - 0.02, 0.44, 0.36, z, p.pick([(0.80, 0.81, 0.82), (0.35, 0.37, 0.40), p.accent]), p.pick([ALU, STEEL]), under="", name="boxes")
    p.box = (s * 0.60, p.arm[1] - 0.02, z)
    p.pallet(s * p.r(1.5, 1.7), p.arm[1] - p.r(0.75, 0.95), np.pi / 2 if p.maybe() else 0.0, p.rng.integers(2, 4))
    if p.maybe(0.7):
        t = p.table(-s * p.r(1.4, 1.7), p.arm[1] - p.r(0.6, 0.9), 1.0, 0.6, high, None, p.accent)
        _parts(p, t, 0.2, 0.05, t.high)
    y2 = y + p.r(1.7, 1.9)
    if p.maybe(0.7):
        o = p.conveyor(0, y2, long, wide, high, rollers=p.maybe(), clear=0.0)
        p.on_belt(o, long, wide, 0.0, put)
    p.fence(-p.w / 2 + 0.6, y2 + 0.85, p.w / 2 - 0.6, y2 + 0.85)
    for x in (-3.2, 0.0, 3.2):
        if p.maybe(0.8) and p.d / 2 - y2 > 2.0:
            p.rack(x, p.d / 2 - 0.65)
    p.tape(-2.6, p.arm[1] - 0.7, 2.6, y + 0.8)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    _factory_things(p, [(-x, -d, 0), (x, -d, 0), (-2.4, -d, np.pi), (2.4, -d, np.pi), (0, -d, np.pi)])
    p.door("s", p.r(-1.5, 1.5), wide=1.1)
    return p


def small_line(room):
    """The same for a small arm on a table, as in a training room."""
    rng = np.random.default_rng([room, 78])
    p = Place(room, p_style := "clean" if rng.random() < 0.5 else "warm", (rng.uniform(6, 7.5), rng.uniform(5.5, 6.5)), (3.4, 3.0), rng.uniform(2.7, 3.2))
    high = p.r(0.70, 0.78)
    look = p.pick([(0.82, 0.80, 0.74), (0.75, 0.76, 0.78), (0.35, 0.37, 0.40), ("plank_flooring", 1.2, [1] * 3)])
    p.table(0, 0, 2.0, 0.85, high, look, p.pick([ALU, STEEL]))
    wide, y, top = 0.14, p.r(0.10, 0.14), high + 0.045
    o = p.m.on(p.spec.worldbody.add_body(name="small_belt", pos=[0, y, 0]))
    paint = p.pick([ALU, (0.85, 0.86, 0.87), p.accent])
    o.box((0, 0, top - 0.015), (1.45, wide, 0.03), (0.12, 0.13, 0.14))
    for s in (-1, 1):
        o.box((0, s * (wide / 2 + 0.006), top - 0.012), (1.45, 0.012, 0.034), paint)
        for u in (-0.6, -0.2, 0.2, 0.6):
            o.box((u, s * (wide / 2 + 0.004), (high + top) / 2 - 0.015), (0.03, 0.014, top - high - 0.02), paint)
    o.block((0, 0, (high + top) / 2 - 0.002), (1.45, wide + 0.02, top - high))
    p.moving_belt(y, top, wide, 0.42, high)
    p.arm, p.side = (0.0, y - p.r(0.245, 0.255)), p.pick([-1, 1])
    p.box = (p.side * 0.245, p.arm[1] + 0.05, high)
    p.goods([(-p.w / 2 + 0.6, -p.d / 2 + 0.6, 0), (p.w / 2 - 0.6, -p.d / 2 + 0.6, 0)], ["tool_cart", "industrial_storage_cart"] if p_style == "clean" else ["potted_plant_01", "tool_cart"])
    for q in (-1.5, 1.2):
        p.window("n", q)
    p.sign("n", 0.0, 1.8, 1.1, 0.8, WHITE), p.door("s", p.r(-2, 2)), p.stool(p.r(-0.7, 0.7), -0.9)
    return p


def repair_workshop(room):
    """A bench where things are repaired: a machine that is taken apart, tools on the wall, spare parts."""
    p = _hall(room)
    wide, deep, high = p.r(1.6, 2.1), p.r(0.78, 0.92), p.r(0.80, 0.98)
    top = p.pick([("brown_planks_03", 1.0, [1.1, 1.05, 1.0]), ("metal_plate_02", 0.8, [0.95] * 3), (0.25, 0.42, 0.36), (0.60, 0.62, 0.64), ("dark_wood", 1.0, [1.3] * 3)])
    legs, x0, s = p.pick([p.accent, STEEL, ALU]), p.r(-0.3, 0.3), p.pick([-1, 1])
    t = p.table(x0, 0.55, wide, deep, high, top, legs, under="drawers")
    p.rail(t, wide, deep, high)
    t.model("bench_vice_01", (s * (wide / 2 - 0.14), -deep / 2 + 0.2, high), p.r(-0.3, 0.3), 0.8)
    if p.maybe(0.7):
        t.model("Drill_01", (-s * (wide / 2 - 0.16), deep / 2 - 0.30, high), p.r(-1, 1))
    x1 = x0 + s * (wide / 2 + p.r(0.9, 1.1))                                    # a big gearbox on a stand, its cover taken off
    o = p.m.on(p.spec.worldbody.add_body(name="machine", pos=[x1, 0.75, 0], quat=yaw_quat(p.r(-0.4, 0.4))))
    look = p.pick([p.accent, (0.25, 0.40, 0.35), (0.50, 0.52, 0.55)])
    for a in (-0.35, 0.35):
        for b in (-0.22, 0.22):
            o.box((a, b, 0.25), (0.06, 0.06, 0.5), STEEL)
    o.box((0, 0, 0.51), (0.85, 0.55, 0.04), STEEL)
    o.round_box((0, 0.05, 0.75), (0.62, 0.34, 0.44), 0.04, look, edge=0.02)
    o.box((0, -0.122, 0.75), (0.50, 0.012, 0.32), DARK)
    for u, r, col in ((-0.13, 0.10, ALU), (0.07, 0.075, (0.72, 0.56, 0.25)), (0.18, 0.05, ALU)):                       # its gears
        o.rod((u, -0.17, 0.75), (u, -0.13, 0.75), r, col)
        o.rod((u, -0.19, 0.75), (u, -0.12, 0.75), 0.02, STEEL)
        for a in np.arange(0, 2 * np.pi, 2 * np.pi / 16):
            o.box((u + r * np.cos(a), -0.15, 0.75 + r * np.sin(a)), (0.014, 0.038, 0.014), col, quat=[np.cos(a / 2), 0, -np.sin(a / 2), 0])
    o.rod((0.31, 0.05, 0.78), (0.48, 0.05, 0.78), 0.03, ALU)
    o.block((0, 0, 0.5), (0.95, 0.60, 1.0))
    p.m.panel((x1 - s * 0.1, 0.18, 0.18), 0.52, 0.34, look, SOUTH, 0.02, what="cover")
    if p.maybe(0.6):
        t = p.table(x0 - s * p.r(1.5, 1.8), -0.7, 1.0, 0.65, high, top, legs, yaw=np.pi / 2)
    p.tape(-2.5, -1.45, 2.5, 1.3)
    if p.maybe(0.7):
        p.stool(x0 + s * (wide / 2 + 0.1), -0.45)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    p.by_wall("w", p.r(-1, 1), "metal_tool_chest", 1.2), p.by_wall("n", -1.2, "steel_frame_shelves_03"), p.by_wall("n", 1.4, "steel_frame_shelves_02")
    p.goods([(-x, -d, 0), (x, -d, 0), (-2.0, -d, np.pi), (1.9, -d, np.pi), (x, d - 0.5, 0)],
            list(p.rng.choice(["old_drill_press", "old_military_compressor", "portable_welding_cart", "portable_generator", "tool_cart", "metal_jerrycan", "Barrel_02", "hand_truck"], 5, replace=False)))
    p.by_wall("e", p.r(-1, 1), "korean_fire_extinguisher_01"), p.sign("n", p.r(-3, 3), 2.2, 1.2, 0.8, WHITE), p.door("s", 0.0, wide=1.1)
    return p


def assembly_bench(room):
    p = _hall(room)
    wide, deep, high = p.r(1.5, 2.0), p.r(0.75, 0.9), p.r(0.80, 1.0)
    top = p.pick([(0.80, 0.81, 0.82), ("brown_planks_03", 1.0, [1.1, 1.05, 1.0]), (0.35, 0.50, 0.42), (0.22, 0.24, 0.27), ("plank_flooring", 1.2, [1] * 3)])
    legs = p.pick([ALU, p.accent, STEEL])
    x0, gap = p.r(-0.4, 0.4), p.r(1.9, 2.3)
    for k, (x, y) in enumerate(((x0, 0.55), (x0 + wide + 0.5, 0.55), (x0 - wide - 0.5, 0.55), (x0, 0.55 + gap))):
        if k in (1, 2) and p.maybe(0.35) or k == 3 and p.maybe(0.3):
            continue
        t = p.table(x, y, wide, deep, high, top, legs, under=p.pick(["drawers", "shelf"]))
        p.rail(t, wide, deep, high)
        s = p.pick([-1, 1])
        _parts(p, t, s * (wide / 2 - 0.2), 0.0, high, 4, 3)
        if p.maybe(0.6):
            t.model("Drill_01", (-s * (wide / 2 - 0.15), 0.05, high), p.r(-1, 1))
        if p.maybe(0.5):
            t.screen((-s * (wide / 2 - 0.28), deep / 2 - 0.30, high), SOUTH, 0.42, 0.26, rng=p.rng)
        if p.maybe(0.7):
            p.stool(x + p.r(-0.3, 0.3) + (wide / 2 + 0.2 if k == 0 else 0), y - deep / 2 - (0.75 if k else 0.1))
    if p.maybe(0.6):
        t = p.table(x0 + p.pick([-1, 1]) * p.r(1.0, 1.5), -1.65, 1.0, 0.65, high, top, legs)
    p.tape(-2.5, -1.15, 2.5, 1.3)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    p.by_wall("w", p.r(-1, 1), "metal_tool_chest", 1.2)
    _factory_things(p, [(-x, -d, 0), (x, -d, 0), (-x, d, 0), (x, d - 0.4, 0), (1.5, -d, np.pi), (-1.7, -d, np.pi)])
    p.door("s", 0.0, wide=1.1)
    return p


def packing_station(room):
    p = _hall(room)
    high, s = p.r(0.76, 0.92), p.pick([-1, 1])
    wide = p.r(0.5, 0.65)
    long = p.w - 2.5
    o = p.conveyor(0, 0.75, long, wide, high, rollers=p.maybe(0.75), clear=0.95)
    p.on_belt(o, long, wide, 0.95, lambda o, x, y: p.carton(o, x, y, o.high))
    top = p.pick([(0.82, 0.80, 0.74), ("brown_planks_03", 1.0, [1.1] * 3), (0.75, 0.76, 0.78), (0.35, 0.37, 0.40)])
    w = p.r(1.3, 1.7)
    t = p.table(s * p.r(1.3, 1.6), -1.05, w, 0.8, high, top, p.accent)
    p.carton(t, s * (w / 2 - 0.22), 0.1, high, (0.34, 0.26, 0.2))
    t.box((-s * (w / 2 - 0.13), 0.25, high + 0.07), (0.17, 0.2, 0.14), STEEL)     # label printer
    t.box((-s * (w / 2 - 0.13), 0.147, high + 0.05), (0.10, 0.006, 0.02), WHITE)
    t.block((-s * (w / 2 - 0.13), 0.25, high + 0.07), (0.17, 0.2, 0.14))
    if p.maybe(0.7):
        t.screen((0.0, 0.27, high), SOUTH, 0.45, 0.28, rng=p.rng)
    for k in range(3):                                                          # flat cartons, standing
        p.m.box((s * (p.w / 2 - 0.35 - 0.05 * k), -1.0, 0.5), (0.03, 0.9, 1.0 - 0.1 * k), [c * p.r(0.9, 1.1) for c in (0.68, 0.51, 0.33)])
    p.m.block((s * (p.w / 2 - 0.4), -1.0, 0.5), (0.2, 0.9, 1.0))
    for x in np.arange(-p.w / 2 + 1.7, p.w / 2 - 1.2, 2.55):
        p.rack(x, p.d / 2 - 0.6)
    p.pallet(-s * p.r(2.9, 3.3), p.r(-1.9, -1.2), p.pick([0, np.pi / 2]))
    if p.maybe():
        p.pallet(-s * p.r(2.6, 3.2), 2.35)
    p.tape(-2.5, -1.7, 2.5, 1.4)
    x, d = p.w / 2 - 0.7, p.d / 2 - 0.8
    p.goods([(-x, -d, 0), (x, -d, 0), (0.5, -d, np.pi)], ["hand_truck", "industrial_pastic_container", p.pick(["plastic_crate_01", "tool_cart", "plastic_container"])])
    p.sign("s", -s * 2.5, 1.9, 1.2, 0.8, WHITE)
    p.by_wall("w", p.r(0, 1), "korean_fire_extinguisher_01")
    p.m.model("rollershutter_door", (s * 1.6, -p.d / 2 + 0.2, 0), np.pi, solid=False)
    return p


def _instrument(p, o, x, y, z, wide=0.34, high=0.17, deep=0.30):
    """An oscilloscope or a power supply."""
    look = p.pick([SOFT, WHITE, (0.55, 0.58, 0.62), DARK])
    o.round_box((x, y, z + high / 2 + 0.01), (wide, deep, high), 0.012, look)
    f = y - deep / 2
    o.box((x - 0.18 * wide, f - 0.002, z + high * 0.56), (0.52 * wide, 0.005, 0.66 * high), (0.04, 0.10, 0.14))
    c = p.pick([(1.0, 0.85, 0.1), GREEN, GLOW])
    for k in range(12):                                                         # a wave on the screen
        u = (k - 5.5) / 12
        o.box((x - 0.18 * wide + 0.48 * wide * u, f - 0.005, z + high * (0.56 + 0.2 * np.sin(12 * u))), (0.05 * wide, 0.002, 0.006), c, glow=1.0)
    for i in range(3):
        for j in range(2):
            o.rod((x + wide * (0.17 + 0.12 * i), f, z + high * (0.38 + 0.32 * j)), (x + wide * (0.17 + 0.12 * i), f - 0.014, z + high * (0.38 + 0.32 * j)), 0.011, DARK if look != DARK else SOFT)
    o.block((x, y, z + high / 2), (wide, deep + 0.03, high + 0.02))


def test_bench(room):
    p = Place(room, p_style := ("clean" if room % 3 else "factory"), (p_rng := np.random.default_rng([room, 78])).uniform(6.5, 8.0, 2), (5.0, 4.4), p_rng.uniform(2.9, 3.3) if p_style == "clean" else 4.3)
    high, wide, deep = p.r(0.76, 0.92), p.r(1.6, 2.0), 0.85
    mat = p.pick([(0.12, 0.30, 0.55), (0.15, 0.42, 0.30), (0.40, 0.42, 0.45), (0.13, 0.14, 0.16)])
    x0 = p.r(-0.3, 0.3)
    for k, (x, y) in enumerate(((x0, 0.65), (x0 - wide - 0.25, 0.65), (x0 + wide + 0.25, 0.65))):
        if abs(x) + wide / 2 > p.w / 2 - 0.1 or k and p.maybe(0.25):
            continue
        t = p.table(x, y, wide, deep, high, mat, ALU, under=p.pick(["drawers", "shelf"]))
        o = p.m.on(p.spec.worldbody.add_body(name=f"over_{k}", pos=[x, y, 0]))    # a shelf with instruments
        for a in (-1, 1):
            o.box((a * (wide / 2 - 0.03), deep / 2 - 0.05, 0.9), (0.04, 0.04, 1.8), ALU)
        o.box((0, deep / 2 - 0.17, high + 0.42), (wide, 0.32, 0.02), SOFT)
        o.block((0, deep / 2 - 0.17, high + 0.5), (wide, 0.32, 0.18))
        u = -wide / 2 + 0.24
        while u < wide / 2 - 0.2:
            _instrument(p, o, u, deep / 2 - 0.17, high + 0.43, p.r(0.28, 0.36), p.r(0.14, 0.19))
            u += p.r(0.4, 0.5)
        s = p.pick([-1, 1])
        t.screen((s * (wide / 2 - 0.3), 0.17, high), SOUTH, 0.48, 0.29, rng=p.rng)
        if p.maybe(0.7):
            t.model(p.pick(["industrial_microscope", "retro_multimeter"]), (-s * (wide / 2 - 0.15), 0.05, high), np.pi, 0.8)
        for q in range(2):                                                      # circuit boards
            a, b = s * (wide / 2 - 0.18), -0.12 - 0.17 * q
            t.box((a, b, high + 0.004), (0.16, 0.11, 0.004), p.pick([(0.05, 0.35, 0.18), (0.08, 0.20, 0.45), (0.45, 0.08, 0.08)]))
            for _ in range(7):
                t.box((a + p.r(-0.06, 0.06), b + p.r(-0.04, 0.04), high + 0.01), (p.r(0.008, 0.03), p.r(0.008, 0.02), 0.009), p.pick([DARK, ALU, (0.7, 0.6, 0.3)]))
            t.block((a, b, high + 0.008), (0.16, 0.11, 0.016))
        p.stool(x + s * (wide / 2 - 0.25), y - deep / 2 - (0.8 if k else 0.15))
    if p.maybe(0.7):
        t = p.table(p.pick([-1, 1]) * p.r(0.9, 1.4), -1.45, 1.2, 0.7, high, mat, ALU)
        _parts(p, t, 0.42, 0.1, high, 3, 3)
    for k, u in enumerate((-1.6, 1.6)):
        p.cupboard(u, -p.d / 2 + 0.3, np.pi, p.r(0.9, 1.2), look=p.pick([WHITE, SOFT, STEEL]))
    p.door("s", 0.0)
    if p_style == "clean":
        p.window("n", -1.4), p.window("n", 1.4)
    p.sign("w", 0.5, 1.7, 1.0, 0.7, WHITE)
    p.by_wall("e", -1.2, "potted_plant_02") if p.maybe(0.4) else p.bin(p.w / 2 - 0.4, -1.2)
    return p


def _lab_bench(p, x, y, wide, deep, high, top, yaw=0.0):
    t = p.table(x, y, wide, deep, high, top, WHITE, yaw, under=None, name="bench")
    o = p.m.on(p.spec.worldbody.add_body(name=f"cabinet_{len(p.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
    look = p.pick([WHITE, (0.86, 0.88, 0.90), [0.5 + 0.5 * c for c in p.accent]])
    o.box((0, 0, 0.05), (wide - 0.1, deep - 0.16, 0.1), STEEL)
    o.box((0, 0, (high + 0.06) / 2), (wide - 0.03, deep - 0.06, high - 0.14), WHITE)
    n = max(2, round(wide / 0.5))
    for s in (-1, 1):
        for k in range(n):
            u, a = (k - (n - 1) / 2) * (wide - 0.04) / n, (wide - 0.04) / n - 0.012
            o.box((u, s * (deep / 2 - 0.026), high - 0.13), (a, 0.012, 0.15), look)
            o.box((u, s * (deep / 2 - 0.026), (high - 0.22 + 0.11) / 2), (a, 0.012, high - 0.34), look)
            o.box((u, s * (deep / 2 - 0.012), high - 0.10), (0.14, 0.012, 0.012), ALU)
            o.box((u + 0.36 * a, s * (deep / 2 - 0.012), high - 0.34), (0.012, 0.012, 0.14), ALU)
    return t


def _reagents(p, x, y, wide, high, yaw=0.0):
    """A shelf for bottles over the middle or the back of a bench."""
    o = p.m.on(p.spec.worldbody.add_body(name=f"reagents_{len(p.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
    for a in (-1, 0, 1):
        o.box((a * (wide / 2 - 0.02), 0, high + 0.42), (0.03, 0.05, 0.84), ALU)
    for z in (0.40, 0.72):
        o.box((0, 0, high + z), (wide, 0.24, 0.016), (0.70, 0.80, 0.84), shine=0.8)
        for s in (-1, 1):
            p.bottles(o, -wide / 2 + 0.1, wide / 2 - 0.1, s * 0.06, high + z + 0.008, int(wide / p.r(0.11, 0.16)))
    o.block((0, 0, high + 0.65), (wide, 0.24, 0.54))


def _fume_hood(p, x, y, yaw, wide=1.6):
    o = p.m.on(p.spec.worldbody.add_body(name=f"hood_{len(p.spec.bodies)}", pos=[x, y, 0], quat=yaw_quat(yaw)))
    o.box((0, 0, 0.42), (wide, 0.8, 0.84), WHITE)
    for s in (-1, 1):
        o.box((s * wide / 4, -0.405, 0.40), (wide / 2 - 0.03, 0.012, 0.66), (0.86, 0.88, 0.90))
        o.box((s * (wide / 2 - 0.05), 0, 1.5), (0.1, 0.8, 1.32), WHITE)
    o.box((0, 0, 0.86), (wide, 0.82, 0.04), DARK)
    o.box((0, 0.36, 1.45), (wide, 0.06, 1.2), SOFT)
    o.round_box((0, 0, 2.18), (wide, 0.8, 0.36), 0.03, WHITE)
    o.box((0, -0.36, 1.68), (wide - 0.2, 0.012, 0.66), (0.62, 0.75, 0.80), shine=0.9)
    o.box((0, -0.37, 1.34), (wide - 0.2, 0.03, 0.03), ALU)
    o.box((0.3 * wide, -0.405, 2.18), (0.2, 0.012, 0.12), (0.12, 0.45, 0.35), glow=0.6)
    p.bottles(o, -0.5, 0.1, 0.15, 0.88, 5)
    p.hotplate(o, 0.45, 0.0, 0.88)
    o.rod((0, 0.1, 2.3), (0, 0.1, p.high), 0.12, ALU)
    o.block((0, 0, 1.18), (wide, 0.82, 2.36))


def _lab(room):
    rng = np.random.default_rng([room, 78])
    return Place(room, "clean", rng.uniform([6.8, 6.4], [8.2, 7.6]), (5.4, 4.8), rng.uniform(2.9, 3.2))


LAB_TOPS = [(0.16, 0.17, 0.19), (0.92, 0.93, 0.94), (0.80, 0.83, 0.86), (0.35, 0.42, 0.50)]


def chemistry_lab(room):
    p = _lab(room)
    top, high, wide = p.pick(LAB_TOPS), p.r(0.84, 0.95), p.r(2.1, 2.6)
    for y0 in (0.55,):                                                          # an island: two benches back to back, bottles in the middle
        x = p.r(-0.3, 0.3)
        for s in (-1, 1):
            t = _lab_bench(p, x, y0 + s * 0.40, wide, 0.78, high, top, 0 if s < 0 else np.pi)
            q = p.pick([-1, 1])
            things = [lambda u, v: p.hotplate(t, u, v, high), lambda u, v: p.balance(t, u, v, high), lambda u, v: p.vials(t, u, v, high),
                      lambda u, v: p.centrifuge(t, u, v, high)]
            for k, i in enumerate(p.rng.permutation(4)[:3]):
                things[i]((q * (wide / 2 - 0.2), -q * (wide / 2 - 0.2), q * (wide / 2 - 0.55))[k], 0.02)
        _reagents(p, x, y0, wide - 0.1, high)
    for k, u in enumerate((-0.27 * p.w, 0.12 * p.w)):
        if p.maybe(0.85):
            _fume_hood(p, u, p.d / 2 - 0.46, 0, p.r(1.4, 1.8))
    p.cupboard(0.40 * p.w, p.d / 2 - 0.3, 0, 1.0, glass=True)
    t = _lab_bench(p, p.pick([-1, 1]) * p.r(1.0, 1.4), -1.65, 1.5, 0.7, high, top)
    p.vials(t, -0.55, 0.15, high, 8, 5)
    if p.maybe():
        t.model("industrial_microscope", (0.58, 0.08, high), np.pi, 0.85)
    p.cupboard(-p.w / 2 + 0.3, -0.5, np.pi / 2, 1.2, glass=p.maybe(0.7))
    p.window("e", 0.8), p.window("e", -1.2)
    p.door("s", p.r(-0.5, 0.5))
    p.stool(p.w / 2 - 0.7, -1.6), p.bin(p.w / 2 - 0.4, -p.d / 2 + 0.5)
    p.sign("w", 1.5, 1.7, 0.7, 0.9, YELLOW, DARK)
    return p


def _blood_rack(p, o, x, y, z, nx=10, ny=5):
    """Standing blood tubes with coloured caps."""
    o.box((x, y, z + 0.03), (nx * 0.021 + 0.015, ny * 0.021 + 0.015, 0.06), p.pick([(0.2, 0.45, 0.75), WHITE, (0.85, 0.5, 0.15), GREEN]))
    caps = [(0.45, 0.20, 0.60), RED, (0.15, 0.40, 0.75), (0.95, 0.75, 0.15), GREEN]
    for i in range(nx):
        for j in range(ny):
            if p.maybe(0.8):
                q = (x + (i - (nx - 1) / 2) * 0.021, y + (j - (ny - 1) / 2) * 0.021)
                o.rod((*q, z + 0.055), (*q, z + 0.085), 0.0065, (0.45, 0.05, 0.05), shine=0.8)
                o.rod((*q, z + 0.085), (*q, z + 0.103), 0.008, caps[(i // 3 + j) % 5] if p.maybe(0.8) else p.pick(caps))
    o.block((x, y, z + 0.052), (nx * 0.021 + 0.015, ny * 0.021 + 0.015, 0.104))


def blood_lab(room):
    p = _lab(room)
    top, high, wide = p.pick(LAB_TOPS[1:]), p.r(0.80, 0.94), p.r(2.0, 2.5)
    x, y = p.r(-0.3, 0.3), 0.35
    t = _lab_bench(p, x, y, wide, 0.8, high, top)
    s = p.pick([-1, 1])
    p.centrifuge(t, s * (wide / 2 - 0.25), 0.05, high, big=p.maybe(0.5))
    _blood_rack(p, t, -s * (wide / 2 - 0.17), 0.18, high)
    _blood_rack(p, t, -s * (wide / 2 - 0.17), 0.02, high)
    if p.maybe(0.6):
        t.screen((-s * (wide / 2 - 0.55), 0.26, high), SOUTH, 0.42, 0.26, rng=p.rng)
    if p.maybe(0.7):                                                            # tubes arrive on a narrow belt
        o = p.conveyor(0, 1.55, p.w - 1.2, 0.22, high, clear=0.0)
        for u in np.arange(-p.w / 2 + 0.9, p.w / 2 - 0.9, 0.16):
            if p.maybe(0.7):
                o.rod((u, 1.55 - o.body.pos[1], high), (u, 1.55 - o.body.pos[1], high + 0.02), 0.02, DARK)
                o.rod((u, 1.55 - o.body.pos[1], high + 0.02), (u, 1.55 - o.body.pos[1], high + 0.09), 0.0075, (0.45, 0.05, 0.05))
                o.rod((u, 1.55 - o.body.pos[1], high + 0.09), (u, 1.55 - o.body.pos[1], high + 0.11), 0.009, p.pick([(0.45, 0.20, 0.60), RED, (0.15, 0.40, 0.75), YELLOW]))
    for u in (-0.30 * p.w, 0.0, 0.30 * p.w):
        p.analyser(u, p.d / 2 - 0.5, 0, p.r(1.4, 1.8), high=p.r(1.25, 1.6))
    t = _lab_bench(p, -s * p.r(1.0, 1.4), -1.65, 1.5, 0.7, high, top)
    _blood_rack(p, t, 0.55, 0.15, high)
    if p.maybe():
        p.centrifuge(t, -0.55, 0.05, high)
    p.cupboard(p.w / 2 - 0.3, -0.6, -np.pi / 2, 1.2, glass=True)
    p.window("w", 0.6), p.door("s", p.r(-0.5, 0.5))
    p.bin(p.w / 2 - 0.4, -p.d / 2 + 0.5, YELLOW), p.stool(-p.w / 2 + 0.7, -0.6)
    p.sign("w", -1.4, 1.6, 0.7, 0.9, WHITE, (0.1, 0.45, 0.45))
    return p


def hospital_room(room):
    rng = np.random.default_rng([room, 78])
    p = Place(room, "clean", rng.uniform([5.8, 5.4], [7.0, 6.4]), (5.0, 4.6), rng.uniform(2.7, 3.0))
    s, m = p.pick([-1, 1]), p.m
    bx, sheet = s * p.r(1.05, 1.35), p.pick([(0.92, 0.95, 0.97), (0.60, 0.78, 0.85), (0.70, 0.85, 0.75), (0.75, 0.78, 0.88)])
    b = m.on(p.spec.worldbody.add_body(name="hospital_couch", pos=[bx, p.d / 2 - 1.2, 0]))
    b.round_box((0, 0, 0.36), (0.92, 2.05, 0.10), 0.05, SOFT)
    b.round_box((0, 0, 0.50), (0.88, 2.0, 0.18), 0.10, WHITE, edge=0.05)
    b.round_box((0, -0.28, 0.555), (0.92, 1.4, 0.12), 0.08, sheet, edge=0.05)
    b.round_box((0, 0.76, 0.645), (0.60, 0.36, 0.12), 0.10, WHITE, edge=0.055)
    for v, h in ((1.04, 0.62), (-1.04, 0.42)):
        b.round_box((0, v, 0.35 + h / 2), (0.92, 0.05, h), 0.02, p.pick([WHITE, (0.72, 0.55, 0.38), p.accent]))
    for a in (-1, 1):
        for z in (0.70, 0.84):
            b.rod((a * 0.47, 0.15, z), (a * 0.47, 0.85, z), 0.013, ALU)
        for v in (0.15, 0.50, 0.85):
            b.rod((a * 0.47, v, 0.40), (a * 0.47, v, 0.84), 0.011, ALU)
        for v in (-0.85, 0.85):
            b.rod((a * 0.36, v, 0.10), (a * 0.36, v, 0.33), 0.03, STEEL)
            b.wheel(a * 0.36, v, 0.06, 0.15)
    b.block((0, 0, 0.32), (0.96, 2.12, 0.64))
    # wall panel with light, gas outlets and a monitor on an arm
    y = p.d / 2 - 0.06
    m.box((bx, y, 1.55), (1.7, 0.08, 0.24), WHITE)
    m.box((bx, y - 0.042, 1.63), (1.6, 0.006, 0.05), (1, 1, 0.95), glow=1.0)
    for k, c in enumerate((WHITE, GREEN, YELLOW, RED, GLOW)):
        m.rod((bx - 0.5 + 0.2 * k, y - 0.04, 1.50), (bx - 0.5 + 0.2 * k, y - 0.07, 1.50), 0.03, c)
    m.rod((bx - s * 0.75, y, 1.75), (bx - s * 0.75, y - 0.35, 1.75), 0.02, ALU)
    m.screen((bx - s * 0.75, y - 0.38, 1.55), SOUTH, 0.38, 0.28, (0.02, 0.05, 0.08), rng=p.rng)
    px, py = bx + s * 0.68, p.d / 2 - 0.55                                       # drip stand
    m.rod((px, py, 0.05), (px, py, 1.95), 0.012, ALU)
    for k in range(5):
        a = 2 * np.pi * k / 5
        m.rod((px, py, 0.08), (px + 0.25 * np.cos(a), py + 0.25 * np.sin(a), 0.03), 0.012, ALU)
    m.round_box((px, py - 0.03, 1.72), (0.12, 0.03, 0.2), 0.012, (0.82, 0.90, 0.95), shine=0.9)
    m.round_box((px, py - 0.06, 1.15), (0.12, 0.10, 0.2), 0.012, SOFT)
    m.block((px, py, 1.0), (0.4, 0.4, 2.0))
    rail = p.d / 2 - 2.6                                                         # a curtain
    look = p.pick([(0.45, 0.68, 0.75), (0.80, 0.76, 0.62), (0.55, 0.70, 0.55), (0.62, 0.62, 0.78)])
    m.rod((bx - s * 1.25, p.d / 2 - 0.1, 2.35), (bx - s * 1.25, rail, 2.35), 0.014, ALU)
    for k in range(12):
        v = p.d / 2 - 0.12 - 0.05 * k
        m.rod((bx - s * 1.25 + 0.02 * (-1) ** k, v, 0.35), (bx - s * 1.25 + 0.02 * (-1) ** k, v, 2.34), 0.03, look)
    m.block((bx - s * 1.25, p.d / 2 - 0.4, 1.35), (0.1, 0.65, 2.0))
    # where the arm works: a trolley for instruments and a counter
    high = p.r(0.80, 0.95)
    steel = p.pick([(0.80, 0.82, 0.84), (0.92, 0.94, 0.95), (0.62, 0.80, 0.82)])
    t = p.table(-s * p.r(0.35, 0.6), p.r(-0.1, 0.2), p.r(1.0, 1.3), p.r(0.6, 0.7), high, steel, ALU)
    t.open_box((0.33, 0.14, high), (0.26, 0.18, 0.03), ALU, 0.004)
    for k in range(4):
        t.box((0.25 + 0.05 * k, 0.14, high + 0.01), (0.008, 0.14, 0.006), (0.6, 0.62, 0.65))
    if p.maybe(0.6):
        t.model("medical_box", (-0.36, 0.18, high), 0.0, 0.55)
    c = _lab_bench(p, s * p.r(0.9, 1.2), -p.d / 2 + 0.45, 1.8, 0.62, 0.88, p.pick(LAB_TOPS[1:]))
    p.bottles(c, -0.75, -0.45, -0.18, 0.88, 4)
    c.round_box((0.7, -0.12, 0.96), (0.26, 0.2, 0.16), 0.03, WHITE)
    c.block((0.7, -0.12, 0.96), (0.26, 0.2, 0.16))
    p.cupboard(-p.w / 2 + 0.3, -1.4, np.pi / 2, 0.9, look=WHITE)
    p.by_wall("w" if s > 0 else "e", 1.2, "modern_arm_chair_01", 0.9)
    p.window("e" if s > 0 else "w", 0.2, wide=1.8)
    p.door("s", -s * 1.7), p.sign("s", s * 1.4, 1.8, 0.6, 0.45, WHITE, (0.1, 0.45, 0.45))
    return p


def coffee_kiosk(room):
    rng = np.random.default_rng([room, 78])
    p = Place(room, "warm", rng.uniform([6.5, 6.0], [8.5, 7.6]), (5.2, 4.6), rng.uniform(3.0, 3.6))
    m, high, wide = p.m, p.r(0.88, 1.0), p.r(2.2, 2.8)
    top = p.pick([("marble_01", 1.4, [1] * 3), ("dark_wood", 1.0, [1.1] * 3), ("plank_flooring", 1.2, [1] * 3), (0.15, 0.15, 0.16), ("granite_tile_03", 1.0, [1] * 3), (0.90, 0.89, 0.86)])
    front = p.pick([("dark_wood", 0.9, [1.2] * 3), ("plank_flooring", 1.0, [1] * 3), ("brown_planks_03", 1.0, [1.1] * 3), p.accent, WHITE])

    def counter(x, y, w, d, h, face):
        t = p.table(x, y, w, d, h, top, STEEL, under=None, name="counter")
        o = m.on(p.spec.worldbody.add_body(name=f"front_{len(p.spec.bodies)}"))
        for s in (-1, 1):
            o.panel((x, y + s * (d / 2 - 0.05), (h - 0.05) / 2), w - 0.06, h - 0.05, front, s * np.pi / 2, 0.03, solid=False)
            o.panel((x + s * (w / 2 - 0.05), y, (h - 0.05) / 2), d - 0.06, h - 0.05, front, 0 if s > 0 else np.pi, 0.03, solid=False)
        return t
    x, y = p.r(-0.2, 0.2), p.r(0.0, 0.25)
    t = counter(x, y, wide, 0.75, high, 1)
    s = p.pick([-1, 1])
    u = s * (wide / 2 - 0.40)                                                    # the espresso machine
    metal = p.pick([ALU, (0.75, 0.12, 0.10), DARK, WHITE])
    t.round_box((u, 0.10, high + 0.24), (0.66, 0.42, 0.20), 0.03, metal, edge=0.02)
    t.box((u, 0.20, high + 0.08), (0.62, 0.22, 0.14), metal)
    t.box((u, 0.0, high + 0.02), (0.64, 0.44, 0.04), ALU)
    for a in (-0.16, 0.16):
        t.rod((u + a, -0.05, high + 0.10), (u + a, -0.05, high + 0.15), 0.035, ALU)
        t.rod((u + a, -0.05, high + 0.115), (u + a, -0.21, high + 0.10), 0.013, DARK)
        t.rod((u + a * 1.8, -0.10, high + 0.07), (u + a * 1.8, -0.08, high + 0.17), 0.005, ALU)
    t.box((u, -0.113, high + 0.25), (0.20, 0.006, 0.07), (0.1, 0.3, 0.4), glow=0.6)
    t.block((u, 0.05, high + 0.17), (0.68, 0.52, 0.34))
    g = u - s * 0.46                                                            # the grinder
    t.box((g, 0.18, high + 0.13), (0.15, 0.18, 0.26), DARK)
    t.rod((g, 0.18, high + 0.26), (g, 0.18, high + 0.42), 0.07, (0.35, 0.22, 0.14), shine=0.9)
    t.block((g, 0.18, high + 0.21), (0.16, 0.18, 0.42))
    for k in range(p.rng.integers(2, 5)):                                       # paper cups, upside down in stacks
        a = -s * (wide / 2 - 0.10 - 0.1 * k)
        h = p.r(0.12, 0.3)
        t.rod((a, 0.28, high), (a, 0.28, high + h), 0.04, p.pick([WHITE, (0.65, 0.48, 0.30), p.accent]))
        t.block((a, 0.28, high + h / 2), (0.08, 0.08, h))
    back = p.d / 2 - 0.35                                                       # the back counter with shelves and menu
    b = counter(0, back, p.r(2.6, 3.4), 0.6, 0.92, -1)
    for k in range(2):
        z = 1.45 + 0.38 * k
        m.box((0, p.d / 2 - 0.16, z), (2.6, 0.24, 0.03), top if isinstance(top[0], str) else (0.45, 0.30, 0.18))
        for q in np.arange(-1.2, 1.25, 0.13):
            if p.maybe(0.8):
                h = p.r(0.08, 0.2)
                m.rod((q, p.d / 2 - 0.16, z + 0.015), (q, p.d / 2 - 0.16, z + 0.015 + h), p.r(0.03, 0.05), p.pick([(0.35, 0.22, 0.14), WHITE, p.accent, (0.65, 0.48, 0.30), DARK]))
    for q in (-1.0, 0.0, 1.0):
        p.sign("n", q, 2.45, 0.9, 0.55, (0.10, 0.10, 0.11), p.accent)
    b.model("CashRegister_01", (p.pick([-1, 1]) * 1.0, 0, 0.92), 0, 0.6)
    for q in (-1.4, 0.0, 1.4):                                                  # lamps
        m.rod((q, y, p.high - 0.75), (q, y, p.high), 0.006, DARK)
        m.rod((q, y, p.high - 0.95), (q, y, p.high - 0.75), 0.12, p.pick([DARK, p.accent]))
        m.ball((q, y, p.high - 0.96), 0.06, (1, 0.95, 0.8), glow=1.0)
    for k, (a, c) in enumerate(((-1.9, -1.75), (1.9, -1.75))):                   # tables for guests
        if p.maybe(0.85):
            t = p.table(a, c, 0.75, 0.75, 0.74, ("dark_wood", 0.8, [1.2] * 3), DARK, under=None)
            m.model(p.pick(["dining_chair_02", "plastic_monobloc_chair_01"]), (a * 1.45, c, 0), -np.sign(a) * np.pi / 2)
    p.by_wall("w", 0.5, "potted_plant_01"), p.by_wall("e", 0.6, p.pick(["potted_plant_02", "wooden_display_shelves_01"]))
    p.window("s", -1.6, 1.5, 1.8, 1.7), p.window("s", 1.6, 1.5, 1.8, 1.7), p.door("s", 0.0)
    return p


def classroom(room):
    rng = np.random.default_rng([room, 78])
    p = Place(room, "warm" if room % 2 else "clean", rng.uniform([7.0, 6.6], [8.6, 8.0]), (5.4, 5.0), rng.uniform(2.9, 3.3))
    m, high = p.m, p.r(0.72, 0.80)
    top = p.pick([("laminate_floor_02", 1.2, [1.1] * 3), (0.85, 0.78, 0.65), (0.88, 0.89, 0.90), ("plank_flooring_02", 1.2, [1] * 3), (0.60, 0.72, 0.80)])
    legs, wide = p.pick([ALU, DARK, p.accent]), p.r(1.3, 1.6)
    for y in (0.75, -1.05):
        for x in (-1.15, 1.15) if y > 0 or p.maybe(0.7) else (p.pick([-1.15, 1.15]),):
            t = p.table(x, y, wide, p.r(0.68, 0.8), high, top, legs, under=None)
            what, s = p.rng.integers(5), p.pick([-1, 1])
            if what == 0:                                                       # a laptop
                a = s * (wide / 2 - 0.2)
                t.box((a, 0.08, high + 0.009), (0.32, 0.22, 0.018), ALU)
                t.box((a, 0.06, high + 0.019), (0.28, 0.10, 0.002), DARK)
                t.panel((a, 0.20, high + 0.12), 0.32, 0.21, DARK, SOUTH, 0.01, solid=False)
                t.panel((a, 0.194, high + 0.12), 0.29, 0.18, (0.2, 0.45, 0.7), SOUTH, 0.002, solid=False, glow=0.6)
                t.block((a, 0.1, high + 0.11), (0.32, 0.26, 0.22))
            elif what == 1:
                t.model("book_encyclopedia_set_01", (s * (wide / 2 - 0.25), 0.2, high), 0, 0.7)
            elif what == 2:                                                     # the white box of a robot course: back and sides
                a = s * 0.12
                for u, v, q, w in ((a, 0.30, SOUTH, 0.8), (a - 0.4, 0.12, EAST, 0.36), (a + 0.4, 0.12, WEST, 0.36)):
                    t.panel((u, v, high + 0.20), w, 0.40, WHITE, q, 0.012)
            elif what == 3:
                t.screen((s * (wide / 2 - 0.3), 0.18, high), SOUTH, 0.48, 0.29, rng=p.rng)
            else:
                t.model("potted_plant_04", (s * (wide / 2 - 0.12), 0.22, high), 0, 0.9)
            if p.maybe(0.8):
                m.model("SchoolChair_01", (x + p.r(-0.1, 0.1), y + 0.72, 0), 0.0)
    m.panel((0, p.d / 2 - 0.05, 1.55), 3.0, 1.25, ALU, SOUTH, 0.03, solid=False)
    board = p.pick([(0.96, 0.97, 0.98), (0.96, 0.97, 0.98), (0.10, 0.25, 0.18)])
    m.panel((0, p.d / 2 - 0.068, 1.55), 2.92, 1.17, board, SOUTH, 0.006, solid=False)
    ink = [(0.1, 0.25, 0.7), (0.75, 0.1, 0.1), (0.1, 0.5, 0.25)] if board[0] > 0.5 else [WHITE, YELLOW, SOFT]
    for k in range(9):
        w = p.r(0.3, 0.9)
        m.panel((-1.3 + w / 2 + 1.35 * (k // 5), p.d / 2 - 0.073, 1.98 - 0.2 * (k % 5)), w, 0.02, p.pick(ink), SOUTH, 0.002, solid=False)
    m.box((0, p.d / 2 - 0.10, 0.90), (2.9, 0.08, 0.02), ALU)
    p.by_wall("w", 0.8, "wooden_bookshelf_worn", 0.9), p.by_wall("w", -1.4, p.pick(["painted_wooden_shelves", "wooden_display_shelves_01"]))
    for q in (-1.6, 0.4, 2.0):
        p.window("e", q)
    p.by_wall("e", p.d / 2 - 0.8, "potted_plant_01") if p.maybe(0.6) else p.bin(p.w / 2 - 0.4, p.d / 2 - 0.5)
    m.model("wall_clock", (1.9, p.d / 2 - 0.05, 2.2), 0, solid=False)
    p.door("s", p.r(-2, 2)), p.sign("s", -2.6, 1.6, 0.8, 1.0, WHITE)
    return p


BUILD = {5: machine_tending, 6: production_line, 7: assembly_bench, 8: packing_station, 9: test_bench, 10: chemistry_lab,
         11: blood_lab, 12: hospital_room, 13: coffee_kiosk, 14: classroom, 15: repair_workshop, 16: moving_line, 17: small_line}


def place_name(room: int) -> str:
    return (HOUSE | KINDS | LINES)[room // 100]


def rooms() -> list[int]:
    return [100 * k + i for k in KINDS for i in range(1, 31)]


def lines(small: bool = False) -> list[int]:
    return [100 * (17 if small else 16) + i for i in range(1, 31)]


def build(room: int) -> mujoco.MjSpec:
    """The empty workplace, without arm and objects. The same number always gives the same place."""
    return BUILD[room // 100](room).spec
