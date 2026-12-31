"""Objects for the workplaces, made by our own code: machine parts, laboratory tubes, medicine, boxes, tools.

Each kind has MODELS versions with their own sizes and colours. The same number always gives the same object.
Built with z up and the underside at height 0, then turned to y up, like the files of the object library.
"""
import mujoco
import numpy as np

from ita_sim.shapes import Maker

GEOM = mujoco.mjtGeom
MODELS = 8                                         # versions of every kind
STEEL, BRIGHT, BLACK_STEEL, BRASS = (0.52, 0.54, 0.57), (0.72, 0.74, 0.77), (0.17, 0.18, 0.20), (0.78, 0.60, 0.26)
METALS = [BRIGHT, STEEL, BRASS, BLACK_STEEL]
VIVID = [(0.85, 0.12, 0.10), (0.08, 0.30, 0.75), (0.95, 0.70, 0.05), (0.10, 0.55, 0.25), (0.95, 0.42, 0.05), (0.45, 0.15, 0.60), (0.05, 0.55, 0.60), (0.15, 0.15, 0.17)]
PAPER, INK, KRAFT = (0.96, 0.96, 0.94), (0.15, 0.17, 0.22), (0.72, 0.54, 0.35)
TO_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def circle(r, z, n=48, turn=0.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + turn
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def polygon(sides, flat, z, n=48, soft=0.0):
    """A regular polygon with n points, `flat` across its flats. soft: rounded to at most this radius."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    half = np.pi / sides
    r = flat / 2 / np.cos((a + half) % (2 * half) - half)
    if soft:
        r = np.minimum(r, soft)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def rounded(x, y, r, z):
    """A rectangle with round corners."""
    return np.array([[sx * (x / 2 - r) + r * np.cos(a), sy * (y / 2 - r) + r * np.sin(a), z] for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270))
                     for a in np.radians(np.linspace(a0, a0 + 90, 9))])


def ribbed(r, z, n=60):
    """The ring of a screw cap."""
    return circle(r, z, n) * np.c_[np.where(np.arange(n) % 4 < 2, 1.0, 0.95), np.where(np.arange(n) % 4 < 2, 1.0, 0.95), np.ones(n)]


class Part(Maker):
    """Everything is a full size in metres. Solid shapes carry the weight and are not seen."""

    def __init__(self, name, option=""):
        """option: "ring" for a real hole in the middle, "rusty" or "old" for another look."""
        self.option = option
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name=name)
        super().__init__(spec, body)
        self.free = body.add_freejoint()

    # ------------------------------------------------------------ what is seen
    def loft(self, rings, look, closed=False, pos=(0, 0, 0), quat=None, **paint):
        """Skin over rings of points. closed: the last ring joins the first one, so there is a hole in the middle."""
        n, points, faces = len(rings[0]), np.concatenate(rings), []
        pairs = [(i, (i + 1) % len(rings)) for i in range(len(rings) if closed else len(rings) - 1)]
        for i, k in pairs:
            for j in range(n):
                a, b, c, d = i * n + j, i * n + (j + 1) % n, k * n + (j + 1) % n, k * n + j
                faces += [(a, b, c), (a, c, d)]
        if not closed:
            for ring, turn in ((0, -1), (len(rings) - 1, 1)):
                points = np.r_[points, [np.mean(rings[ring], 0)]]
                faces += [(len(points) - 1, ring * n + j, ring * n + (j + 1) % n)[::turn] for j in range(n)]
        name = self.name("mesh")
        self.spec.add_mesh(name=name, uservert=np.ravel(points).tolist(), userface=np.ravel(faces).tolist(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        g = self.body.add_geom(type=GEOM.mjGEOM_MESH, meshname=name, pos=pos, quat=[1, 0, 0, 0] if quat is None else quat, material=self.paint(look, **paint),
                               contype=0, conaffinity=0, group=0, mass=0)
        g.name = self.name("skin")
        return g

    def lathe(self, profile, look, n=48, closed=False, **more):
        """A turned part. profile: (radius, height) from the bottom to the top; closed: outside up, then inside down."""
        return self.loft([circle(r, z, n) for r, z in profile], look, closed, **more)

    def label(self, pos, wide, high, facing, picture, thick=0.0006):
        """A flat printed label. picture: rows x columns x 3."""
        name = self.name("print")
        picture = np.ascontiguousarray(picture, np.uint8)
        t = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, nchannel=3, height=picture.shape[0], width=picture.shape[1])
        t.data = picture.tobytes()
        m = self.spec.add_material(name=name, specular=0.2, shininess=0.3)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        if facing == "up":
            q = [1, 0, 0, 0]
        else:
            q, (c, s) = np.zeros(4), (np.cos(facing), np.sin(facing))
            mujoco.mju_mat2Quat(q, np.array([[-s, 0, c], [c, 0, s], [0, 1, 0]], float).ravel())
        self._geom(GEOM.mjGEOM_BOX, False, name, [wide / 2, high / 2, thick / 2], pos, list(q), "label")

    def wrap(self, r, low, high, look, **paint):
        """A band around a round part."""
        self.lathe([(r, low), (r, high), (r - 0.001, high), (r - 0.001, low)], look, closed=True, **paint)

    # ------------------------------------------------------------ what is felt
    def _solid(self, kind, size, pos, quat=None, **more):
        g = self.body.add_geom(type=kind, size=size, pos=pos, quat=[1, 0, 0, 0] if quat is None else quat, density=1000, group=4, contype=1, conaffinity=15,
                               friction=[0.9, 0.9, 0.001], solref=[0.025, 1.0], solimp=[0.998, 0.998, 0.001, 0.5, 2.0], rgba=[0, 1, 0, 1], **more)
        g.name = self.name("solid")

    def feel_round(self, r, low, high):
        self._solid(GEOM.mjGEOM_CYLINDER, [r, (high - low) / 2, 0], [0, 0, (low + high) / 2])

    def feel_tube(self, r, bore, low, high, n=12):
        """Like feel_round; with the option "ring" there is a hole, made of n boxes."""
        if self.option != "ring":
            return self.feel_round(r, low, high)
        for a in np.arange(n) * 2 * np.pi / n:
            mid = (r + bore) / 2
            self._solid(GEOM.mjGEOM_BOX, [(r - bore) / 2, mid * np.tan(np.pi / n), (high - low) / 2], [mid * np.cos(a), mid * np.sin(a), (low + high) / 2], [np.cos(a / 2), 0, 0, np.sin(a / 2)])

    def feel_box(self, pos, size, quat=None):
        self._solid(GEOM.mjGEOM_BOX, [x / 2 for x in size], pos, quat)

    def feel_hull(self, points):
        name = self.name("mesh")
        self.spec.add_mesh(name=name, uservert=np.ravel(points).tolist())
        self._solid(GEOM.mjGEOM_MESH, [0, 0, 0], [0, 0, 0], meshname=name)

    def on_moving(self, name, pos, joint, axis, limits, **more):
        """A part that turns or slides, as a maker of its own. pos: its origin."""
        body = self.body.add_body(name=name, pos=pos)
        self.spec.add_exclude(bodyname1=self.body.name, bodyname2=name)       # MuJoCo only leaves this out when the parent can move
        if joint == mujoco.mjtJoint.mjJNT_HINGE:
            limits = np.degrees(limits)
        body.add_joint(name=name, type=joint, axis=axis, range=limits, limited=True, **more)
        p = object.__new__(Part)
        p.__dict__.update(self.__dict__)
        p.body, p.root = body, getattr(self, "root", self)
        return p

    def done(self):
        """Turn it to y up, and make it look rusty or old."""
        for m in self.spec.materials if self.option in ("rusty", "old") else ():
            c = np.array(m.rgba[:3], float)
            c = 0.25 * c + 0.75 * np.array([0.42, 0.17, 0.05]) if self.option == "rusty" else 0.30 * c + 0.45 * c.mean() + 0.06
            m.rgba, m.specular, m.shininess = [*c, m.rgba[3]], 0.05, 0.1
        for b in self.spec.bodies:
            b.pos = TO_Y_UP @ np.array(b.pos)
        for j in self.spec.joints:
            j.axis = TO_Y_UP @ np.array(j.axis)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, TO_Y_UP.ravel())
        for g in self.spec.geoms:
            new = np.zeros(4)
            mujoco.mju_mulQuat(new, q, np.array(g.quat, float))
            g.pos, g.quat = TO_Y_UP @ np.array(g.pos), new
        return self.spec


# ---------------------------------------------------------------- printed things
def printed(rng, wide, high, back, band, cross=False, bars=True):
    """A label: a coloured band, some lines that look like text, and a bar code. Not a real product. wide, high in metres."""
    k = 4000
    h, w = max(24, int(high * k)), max(24, int(wide * k))
    x = np.ones((h, w, 3)) * back
    ink = np.array(INK)
    b = int(h * rng.uniform(0.24, 0.34))
    x[:b] = band
    y, line = b + int(0.07 * h), max(3, int(0.055 * h))
    x[int(b * 0.35):int(b * 0.68), int(0.07 * w):int(w * rng.uniform(0.45, 0.62))] = PAPER              # the name, as a light bar
    while y + line < h * (0.70 if bars else 0.94):
        at, end = int(0.07 * w), int(w * rng.uniform(0.5, 0.92))
        while at < end:                                                                                 # words
            step = int(w * rng.uniform(0.05, 0.16))
            x[y:y + line, at:min(at + step, end)] = 0.55 * ink + 0.45 * np.array(back)
            at += step + max(2, int(0.025 * w))
        y += 2 * line
    if bars:
        at = int(0.45 * w)
        while at < 0.92 * w:
            step = int(rng.integers(2, 6))
            x[int(0.76 * h):int(0.94 * h), at:min(at + step, int(0.92 * w))] = ink
            at += step + int(rng.integers(2, 6))
    if cross:                                                                                           # the green cross of a pharmacy
        c, r, t = (int(b * 0.5), int(0.84 * w)), int(b * 0.36), int(b * 0.13)
        x[c[0] - r:c[0] + r, c[1] - t:c[1] + t] = PAPER
        x[c[0] - t:c[0] + t, c[1] - r:c[1] + r] = PAPER
    return (x * 255).clip(0, 255)


# ---------------------------------------------------------------- the kinds; i: 0 .. MODELS - 1
def gear(p, rng, i):
    teeth, r, h = [16, 20, 24, 18, 28, 22, 14, 26][i], rng.uniform(0.029, 0.034), rng.uniform(0.020, 0.028)
    n, look, bore, web = teeth * 8, [STEEL, BRIGHT, BLACK_STEEL, BRASS, (0.93, 0.93, 0.90), STEEL, (0.10, 0.30, 0.65), BRIGHT][i], rng.uniform(0.006, 0.010), i % 2
    bore = max(bore, 0.0125) if p.option == "ring" else bore
    phase = np.arange(n) % 8
    deep = 4.4 * r / teeth
    edge = r - np.array([1, 0.92, 0.45, 0, 0, 0, 0.45, 0.92])[phase] * deep
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    outer = lambda z, d=0.0: np.c_[(edge - d) * np.cos(a), (edge - d) * np.sin(a), np.full(n, z)]
    body, hub = r - 1.35 * deep, bore + 0.007
    top = h + 0.004
    side = [circle(body - 0.002, h, n), circle(body - 0.003, h - 0.004, n), circle(hub, h - 0.004, n)] if web else []
    p.loft([outer(0, 0.001), outer(0.001), outer(h - 0.001), outer(h, 0.001), *side, circle(hub, h if not web else h - 0.0035, n), circle(hub, top, n), circle(bore, top, n), circle(bore, 0, n)],
           look, closed=True, shine=0.7)
    p.feel_tube(r - 0.25 * deep, bore, 0, h)
    p.feel_tube(hub, bore, 0, top)


def shaft(p, rng, i):
    look, k = [BRIGHT, STEEL, BRIGHT, BLACK_STEEL, STEEL, BRIGHT, BRASS, STEEL][i], rng.uniform(0.92, 1.05)
    r1, r2, r3 = 0.021 * k, 0.0165 * k, 0.0135 * k
    a, b, c = [(0.022, 0.034, 0.090), (0.030, 0.046, 0.100), (0.016, 0.050, 0.095)][i % 3]
    steps = [(r1, 0, a), (r2, a, b), (r3, b, c)] if i % 2 else [(r2, 0, a), (r1, a, b), (r3, b, c)]
    e, profile = 0.0012, []
    for r, z0, z1 in steps:
        profile += [(r - (e if z0 == 0 else 0), z0), (r, z0 + e), (r, z1 - e), (r - e, z1)]
    p.lathe(profile, look, shine=0.9)
    p.box((r3 - 0.0012, 0, (b + c) / 2), (0.003, 0.005, 0.6 * (c - b)), (0.10, 0.10, 0.11))                # the groove for the key
    for r, z0, z1 in steps:
        p.feel_round(r, z0, z1)


def hex_nut(p, rng, i):
    flat, h, look = rng.uniform(0.046, 0.058), rng.uniform(0.026, 0.034), [BRIGHT, BRASS, STEEL, BLACK_STEEL, BRIGHT, (0.80, 0.68, 0.36), STEEL, BRIGHT][i]
    far, bore = flat / 2 / np.cos(np.pi / 6), flat * 0.31
    soft = lambda z, d: polygon(6, flat, z, 48, d)
    rings = [soft(0, flat * 0.49), soft(0.09 * h, far * 0.995), soft(0.91 * h, far * 0.995), soft(h, flat * 0.49), circle(bore * 1.08, h), circle(bore, h - 0.002)]
    turns = 7                                                                                            # the thread inside
    for k in range(turns):
        z = h - 0.002 - (h - 0.004) * (k + 0.5) / turns
        rings += [circle(bore * 0.93, z + 0.0006), circle(bore, z - 0.0012)]
    p.loft(rings + [circle(bore * 1.08, 0)], look, closed=True, shine=0.8)
    if p.option == "ring":
        p.feel_tube(flat / 2, 0.93 * bore, 0, h, 6)
    else:
        p.feel_hull(np.r_[polygon(6, flat, 0, 12), polygon(6, flat, h, 12)])


def bolt(p, rng, i):
    look, r = [BRIGHT, BLACK_STEEL, STEEL, (0.80, 0.68, 0.36), BRIGHT, BLACK_STEEL, STEEL, BRASS][i], rng.uniform(0.0125, 0.0155)
    flat, head, long = 3.0 * r, 1.25 * r, rng.uniform(0.062, 0.082)
    far, top = flat / 2 / np.cos(np.pi / 6), head + long
    if i % 4 == 1:                                                                                       # a round head
        p.lathe([(flat * 0.50, 0), (flat * 0.53, 0.001), (flat * 0.53, head)], look, shine=0.7)
    else:
        p.loft([polygon(6, flat, 0, 48, flat * 0.49), polygon(6, flat, 0.1 * head, 48, far * 0.995), polygon(6, flat, head, 48)], look, shine=0.7)
    plain = head + long * rng.uniform(0.1, 0.35)
    profile, z, step = [(r, head - 0.001), (r, plain)], plain, 0.0030
    while z + step < top - 0.002:
        profile += [(r * 0.88, z + step / 2), (r, z + step)]
        z += step
    p.lathe(profile + [(r * 0.88, top - 0.001), (r * 0.80, top)], look, shine=0.7)
    p.feel_hull(np.r_[polygon(6, flat, 0, 12), polygon(6, flat, head, 12)])
    p.feel_round(r, head, top)


def bearing(p, rng, i):
    r, h, bore = rng.uniform(0.029, 0.034), rng.uniform(0.016, 0.022), rng.uniform(0.0125, 0.0155)
    t, e = 0.21 * (r - bore), 0.0009
    p.lathe([(r - e, 0), (r, e), (r, h - e), (r - e, h), (r - t, h), (r - t, 0)], BRIGHT, closed=True, shine=1.0)
    p.lathe([(bore + t, 0), (bore + t, h), (bore + e, h), (bore, h - e), (bore, e), (bore + e, 0)], BRIGHT, closed=True, shine=1.0)
    seal = [None, (0.10, 0.10, 0.11), (0.55, 0.12, 0.08), None, (0.10, 0.25, 0.50), (0.10, 0.10, 0.11), None, (0.45, 0.47, 0.50)][i]
    mid, ball = (r + bore) / 2, (r - bore) / 2 - t
    if seal:
        p.lathe([(r - t, 0.0015), (r - t, h - 0.0015), (bore + t, h - 0.0015), (bore + t, 0.0015)], seal, closed=True)
    else:
        n = 9
        p.lathe([(mid + 0.0012, 0.3 * h), (mid + 0.0012, 0.7 * h), (mid - 0.0012, 0.7 * h), (mid - 0.0012, 0.3 * h)], BRASS, closed=True)
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            p.ball((mid * np.cos(a), mid * np.sin(a), h / 2), ball, BRIGHT, shine=1.0)
    p.feel_tube(r, bore, 0, h)


def metal_block(p, rng, i):
    """A milled part with a pocket and screw holes."""
    x, y, z = rng.uniform(0.062, 0.085), rng.uniform(0.042, 0.055), rng.uniform(0.028, 0.040)
    look = [(0.78, 0.79, 0.81), STEEL, (0.13, 0.14, 0.16), (0.15, 0.30, 0.60), (0.78, 0.79, 0.81), (0.62, 0.12, 0.12), BRASS, (0.70, 0.72, 0.74)][i]
    low = z * [0.62, 1.0, 0.55, 0.7][i % 4]
    p.round_box((0, 0, low / 2), (x, y, low), 0.004, look, edge=0.0012, shine=0.7)
    if low < z:                                                                                          # a step, or two walls
        for s in ((-1, 1) if i % 4 == 2 else (rng.choice([-1, 1]),)):
            wide = x * (0.24 if i % 4 == 2 else 0.5)
            p.round_box((s * (x - wide) / 2, 0, (low + z) / 2 - 0.0005), (wide, y, z - low + 0.001), 0.004, look, edge=0.0012, shine=0.7)
            p.feel_box((s * (x - wide) / 2, 0, (low + z) / 2), (wide, y, z - low))
    dark = (0.04, 0.04, 0.05)
    if low == z:
        for u in (-1, 1):
            for v in (-1, 1):
                p.lathe([(0.0045, z - 0.001), (0.0045, z + 0.0002), (0.0044, z + 0.0002)], dark, pos=(u * (x / 2 - 0.010), v * (y / 2 - 0.010), 0))
        p.lathe([(0.011, z - 0.001), (0.011, z + 0.0002), (0.0109, z + 0.0002)], dark)
    for u in (-1, 1):
        p.rod((u * x * 0.28, -y / 2 - 0.0002, low / 2), (u * x * 0.28, y / 2 + 0.0002, low / 2), 0.0042, dark)
    p.feel_box((0, 0, low / 2), (x, y, low))


def valve(p, rng, i):
    """A ball valve for a pipe, lying on the flats of its ends, with a lever on top."""
    look, lever, k = [BRASS, BRIGHT, BRASS, STEEL][i % 4], VIVID[[0, 1, 2, 0, 4, 3, 0, 1][i]], rng.uniform(0.92, 1.06)
    half, flat = 0.036 * k, 0.034 * k
    z, lie = flat / 2, [0.5 ** 0.5, 0, 0.5 ** 0.5, 0]                                                    # lie: its z looks along x
    for s in (-1, 1):
        a, b = sorted((s * half, s * 0.45 * half))
        p.loft([polygon(6, flat, a, 48), polygon(6, flat, b, 48)], look, pos=(0, 0, z), quat=lie, shine=0.7)
        p.rod((s * half * 1.0, 0, z), (s * (half + 0.0004), 0, z), flat * 0.33, (0.05, 0.05, 0.06))      # the opening
    p.lathe([(flat * 0.40, -0.5 * half), (flat * 0.47, -0.3 * half), (flat * 0.49, 0), (flat * 0.47, 0.3 * half), (flat * 0.40, 0.5 * half)], look, pos=(0, 0, z), quat=lie, shine=0.7)
    top = flat + 0.010 * k
    p.lathe([(0.0075 * k, z), (0.0075 * k, top)], look)
    long, x0 = 0.062 * k, -0.012 * k
    p.round_box((x0 + long / 2, 0, top + 0.003), (long, 0.013 * k, 0.006), 0.006, lever, edge=0.0015)
    p.lathe([(0.0055, top), (0.0055, top + 0.009), (0.004, top + 0.010)], BRIGHT, n=6)
    p.feel_box((0, 0, z), (2 * half, flat, flat))
    p.feel_box((0, 0, (flat + top) / 2), (0.015 * k, 0.015 * k, top - flat))
    p.feel_box((x0 + long / 2, 0, top + 0.003), (long, 0.013 * k, 0.006))


def battery(p, rng, i):
    r, h = [(0.0165, 0.060), (0.0130, 0.065), (0.0165, 0.060), (0.0160, 0.070)][i % 4]
    a, b = VIVID[i], [(0.12, 0.12, 0.13), BRIGHT, (0.80, 0.62, 0.30), PAPER][(i + i // 4) % 4]
    cut = h * [0.68, 0.30, 0.62, 0.75, 0.35, 0.66, 0.70, 0.28][i]
    p.lathe([(r - 0.002, 0), (r - 0.001, 0.0012), (r - 0.0004, 0.0016)], BRIGHT, shine=0.9)
    p.lathe([(r - 0.0006, 0.0012), (r, 0.002), (r, cut)], a, shine=0.8)
    p.lathe([(r, cut), (r, h - 0.0045), (r - 0.0008, h - 0.0035)], b, shine=0.8)
    p.lathe([(r - 0.001, h - 0.0045), (r - 0.0015, h - 0.003), (r * 0.42, h - 0.003), (r * 0.36, h - 0.002), (r * 0.36, h)], BRIGHT, shine=0.9)
    p.box((r * 0.985, 0, cut * 0.5), (0.0012, 0.0022, 0.010), PAPER)                                     # the plus sign
    p.box((r * 0.985, 0, cut * 0.5), (0.0012, 0.010, 0.0022), PAPER)
    p.feel_round(r, 0, h)


def screwdriver(p, rng, i):
    """Lying on a flat side of its handle."""
    look, grip = VIVID[i], (0.09, 0.09, 0.10)
    r, long, blade = rng.uniform(0.0145, 0.0170), rng.uniform(0.092, 0.108), rng.uniform(0.050, 0.070)
    start = -(long + blade) / 2                                                                          # the middle of the whole tool is in the handle
    along = [0.5 ** 0.5, 0, 0.5 ** 0.5, 0]
    ring = lambda x, k, soft=1.0: polygon(8, 2 * r * k, x, 48, r * k * (1.05 if soft else 1))
    put = dict(pos=(0, 0, r), quat=along)
    p.loft([ring(start, 0.70), ring(start + 0.004, 0.94), ring(start + 0.012, 1.0), ring(start + 0.34 * long, 1.0)], look, shine=0.8, **put)
    p.loft([ring(start + 0.34 * long, 0.985), ring(start + 0.70 * long, 0.985)], grip, shine=0.2, **put)
    p.loft([ring(start + 0.70 * long, 1.0), ring(start + 0.80 * long, 0.86), ring(start + 0.90 * long, 0.72), ring(start + 0.96 * long, 0.80), ring(start + long, 0.62)], look, shine=0.8, **put)
    end = start + long + blade
    p.rod((start + long - 0.002, 0, r), (end - 0.012, 0, r), 0.0034, BRIGHT, shine=1.0)
    if i % 2:
        p.loft([circle(0.0034, end - 0.012, 8), circle(0.0012, end, 8)], (0.25, 0.26, 0.28), **put)
    else:
        p.loft([circle(0.0034, end - 0.012, 8), circle(0.0040, end - 0.006, 8) * (0.4, 1, 1), circle(0.0036, end, 8) * (0.12, 1, 1)], (0.25, 0.26, 0.28), **put)
    turn = lambda q: np.c_[q[:, 2], q[:, 1], r - q[:, 0]]
    p.feel_hull(np.r_[turn(polygon(8, 2 * r, start + 0.004, 16)), turn(polygon(8, 2 * r, start + 0.78 * long, 16))])
    p.feel_box((start + 0.89 * long, 0, r), (0.22 * long, 1.4 * r, 1.4 * r))
    p.feel_box((start + long + blade / 2, 0, r), (blade, 0.006, 0.006))


def tape_roll(p, rng, i):
    r, h, core = rng.uniform(0.031, 0.036), rng.uniform(0.026, 0.050), rng.uniform(0.019, 0.022)
    look = [(0.78, 0.62, 0.40), (0.92, 0.92, 0.88), VIVID[1], VIVID[2], (0.60, 0.44, 0.26), VIVID[0], (0.15, 0.15, 0.16), VIVID[3]][i]
    p.lathe([(r - 0.0006, 0.0005), (r, 0.0012), (r, h - 0.0012), (r - 0.0006, h - 0.0005), (core + 0.002, h - 0.0005), (core + 0.002, 0.0005)], look, closed=True, shine=0.8)
    p.lathe([(core + 0.0022, 0), (core + 0.0022, h), (core, h), (core, 0)], KRAFT, closed=True, shine=0.1)
    p.box((r * 0.82, 0.004, h / 2), (r * 0.42, 0.0012, h - 0.002), look, quat=[np.cos(0.6), 0, 0, np.sin(0.6)])                     # the loose end
    p.feel_tube(r, core, 0, h)


def cardboard_box(p, rng, i):
    x, y, z = rng.uniform(0.080, 0.110), rng.uniform(0.058, 0.070), rng.uniform(0.045, 0.075)
    look = tuple(np.array([KRAFT, KRAFT, (0.80, 0.64, 0.45), (0.62, 0.45, 0.28)][i % 4]) * rng.uniform(0.94, 1.05))
    p.round_box((0, 0, z / 2), (x, y, z), 0.002, look, edge=0.0010, shine=0.1)
    p.box((0, 0, z), (x, 0.0008, 0.0004), tuple(0.5 * np.array(look)))                                   # where the flaps meet
    tape = [(0.86, 0.76, 0.56), (0.92, 0.92, 0.90), VIVID[1], (0.86, 0.76, 0.56)][(i // 2) % 4]
    p.box((0, 0, z + 0.0002), (x + 0.0006, 0.016, 0.0006), tape, shine=0.7)
    for s in (-1, 1):
        p.box((s * (x / 2 + 0.0001), 0, z - 0.009), (0.0006, 0.016, 0.018), tape, shine=0.7)
    w, h = 0.42 * x, 0.55 * z
    p.label((rng.uniform(-0.2, 0.2) * x, -y / 2 - 0.0002, 0.48 * z), w, h, -np.pi / 2, printed(rng, w, h, PAPER, VIVID[(i + 3) % 8]))
    if i % 2:
        p.label((0.26 * x, 0.30 * y, z + 0.0003), 0.034, 0.018, "up", printed(rng, 0.034, 0.018, PAPER, INK))
    p.feel_box((0, 0, z / 2), (x, y, z))


def sample_tube(p, rng, i):
    """A 50 ml tube that stands on its own, with a screw cap and something in it."""
    r, h, cap = rng.uniform(0.0140, 0.0155), rng.uniform(0.092, 0.112), VIVID[[1, 4, 0, 3, 5, 1, 6, 2][i]]
    full = [(0.75, 0.10, 0.10), (0.95, 0.80, 0.30), (0.30, 0.60, 0.90), (0.55, 0.05, 0.08), (0.40, 0.75, 0.45), (0.93, 0.93, 0.95), (0.95, 0.55, 0.20), (0.85, 0.75, 0.55)][i]
    top, level = h - 0.020, rng.uniform(0.35, 0.75) * h
    glass = (0.86, 0.92, 0.95, 0.20)
    p.lathe([(0.45 * r, 0.006), (0.92 * r, 0.018), (0.92 * r, level)], full)
    p.lathe([(r, 0), (r, top), (0.94 * r, top), (0.94 * r, 0)], glass, closed=True, shine=0.9)
    p.loft([ribbed(1.19 * r, top - 0.001), ribbed(1.19 * r, h - 0.0015), ribbed(1.19 * r - 0.0012, h)], cap, shine=0.5)
    p.box((0, -r - 0.0001, 0.45 * top), (0.45 * r, 0.0007, 0.5 * top), PAPER)                            # the white field to write on
    for k in range(4):
        p.box((0.05 * r, -r - 0.0005, (0.26 + 0.11 * k) * top), (0.28 * r, 0.0004, 0.0016), INK)
    p.feel_round(r, 0, top)
    p.feel_round(1.19 * r, top, h)


def beaker(p, rng, i):
    r, h = rng.uniform(0.024, 0.031), rng.uniform(0.060, 0.078)
    full = [(0.20, 0.45, 0.85), (0.90, 0.35, 0.10), (0.20, 0.70, 0.40), (0.95, 0.80, 0.20), (0.75, 0.15, 0.45), (0.35, 0.20, 0.65), (0.15, 0.65, 0.70), (0.85, 0.15, 0.15)][i]
    level, glass, t = rng.uniform(0.35, 0.68) * h, (0.82, 0.91, 0.95, 0.24), 0.0016
    p.lathe([(0.90 * (r - t), 0.0025), (r - t - 0.0003, 0.007), (r - t - 0.0003, level)], full, shine=0.8)
    p.lathe([(0.88 * r, 0), (r, 0.005), (r, h - 0.003), (r + 0.0022, h - 0.001), (r + 0.0018, h), (r - t, h - 0.003), (r - t, 0.005), (0.88 * r, 0.002)], glass, closed=True, shine=1.0)
    for k in range(5):                                                                                   # the marks
        z = (0.2 + 0.14 * k) * h
        for a in np.linspace(-0.25, 0.25 if k % 2 == 0 else 0.0, 7):
            p.box((r * np.cos(a), r * np.sin(a), z), (0.0009, r * 0.09, 0.0011), PAPER, quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])
    p.feel_round(r, 0, h - 0.004)
    p.feel_round(r + 0.0022, h - 0.004, h)


def pill_bottle(p, rng, i):
    r, h = rng.uniform(0.020, 0.027), rng.uniform(0.062, 0.084)
    look = [(0.92, 0.45, 0.06), PAPER, (0.92, 0.45, 0.06), (0.15, 0.40, 0.25), PAPER, (0.90, 0.42, 0.05), (0.20, 0.35, 0.65), PAPER][i]
    top, cap = h - 0.018, PAPER if i not in (1, 4, 7) else VIVID[[0, 1, 0, 0, 3, 0, 0, 4][i]]
    p.lathe([(r - 0.002, 0), (r, 0.002), (r, top - 0.004), (r * 0.85, top)], look, shine=0.8)
    p.wrap(r + 0.0004, 0.16 * h, 0.62 * h, PAPER if look != PAPER else (0.86, 0.92, 0.97))
    p.wrap(r + 0.0007, 0.50 * h, 0.62 * h, VIVID[i])
    for k in range(3):                                                                                   # lines of text around the front
        z = (0.22 + 0.085 * k) * h
        for a in np.arange(-0.9, 0.9 - 0.3 * (k == 0), 0.2):
            if rng.random() < 0.85:
                p.box(((r + 0.0005) * np.cos(a), (r + 0.0005) * np.sin(a), z), (0.0008, 0.16 * r, 0.0018), INK, quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])
    p.loft([ribbed(r, top - 0.001), ribbed(r, h - 0.002), ribbed(r - 0.0018, h)], cap, shine=0.4)
    p.feel_round(r, 0, h)


def medicine_box(p, rng, i):
    x, y, z = rng.uniform(0.075, 0.105), rng.uniform(0.034, 0.050), rng.uniform(0.042, 0.062)
    a = VIVID[[1, 3, 6, 0, 5, 4, 1, 3][i]]
    p.round_box((0, 0, z / 2), (x, y, z), 0.0012, PAPER, edge=0.0006, shine=0.4)
    for s in (-1, 1):
        p.label((0, s * (y / 2 + 0.0001), z / 2), x - 0.001, z - 0.001, s * np.pi / 2, printed(rng, x, z, PAPER, a, cross=True))
        p.label((s * (x / 2 + 0.0001), 0, z / 2), y - 0.001, z - 0.001, 0 if s > 0 else np.pi, printed(rng, y, z, PAPER, a, bars=False))
    p.label((0, 0, z + 0.0001), x - 0.001, y - 0.001, "up", printed(rng, x, y, PAPER, a, cross=True, bars=False))
    p.feel_box((0, 0, z / 2), (x, y, z))


def tray(p, rng, i):
    """A flat tray for parts, a place to put things on."""
    x, y, h, t = rng.uniform(0.165, 0.195), rng.uniform(0.140, 0.160), 0.014, 0.004
    look = [(0.10, 0.28, 0.60), (0.35, 0.37, 0.40), (0.80, 0.12, 0.10), (0.72, 0.74, 0.77), (0.10, 0.45, 0.25), (0.92, 0.93, 0.94), (0.90, 0.60, 0.08), (0.15, 0.16, 0.18)][i]
    p.loft([rounded(x, y, 0.014, 0), rounded(x, y, 0.014, h - 0.001), rounded(x - 0.002, y - 0.002, 0.013, h), rounded(x - 2 * t, y - 2 * t, 0.010, h), rounded(x - 2 * t, y - 2 * t, 0.010, t)], look)
    p.round_box((0, 0, t + 0.0002), (x - 0.016, y - 0.016, 0.0008), 0.008, tuple(0.82 * np.array(look)), edge=0.0002, shine=0.1)
    p.feel_box((0, 0, t / 2), (x, y, t))
    for s in (-1, 1):
        p.feel_box((s * (x - t) / 2, 0, h / 2), (t, y, h))
        p.feel_box((0, s * (y - t) / 2, h / 2), (x, t, h))


MAKE = {"gear": gear, "shaft": shaft, "hex nut": hex_nut, "bolt": bolt, "bearing": bearing, "metal block": metal_block, "valve": valve, "battery": battery,
        "screwdriver": screwdriver, "tape roll": tape_roll, "cardboard box": cardboard_box, "sample tube": sample_tube, "beaker": beaker,
        "pill bottle": pill_bottle, "medicine box": medicine_box, "tray": tray}


def make(word: str, number: int, option: str = "") -> Part:
    from ita_sim import fixtures
    p = Part(f"{word.replace(' ', '_')}_{number}", option)
    if word in MAKE:
        MAKE[word](p, np.random.default_rng([sorted(MAKE).index(word), number]), number)
    elif word not in fixtures.MAKE:                                                                      # a new one for every number
        from ita_sim import skills
        skills.MAKE[word](p, np.random.default_rng([200 + list(skills.MAKE).index(word), number]), number)
    else:
        fixtures.MAKE[word](p, np.random.default_rng([100 + list(fixtures.MAKE).index(word), number]), number)
    return p


def build(word: str, number: int, option: str = "") -> mujoco.MjSpec:
    return make(word, number, option).done()


def measure(word: str, number: int, option: str = ""):
    """Lowest and highest corner of what is seen, z up."""
    m = build(word, number, option).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in np.flatnonzero(m.geom_contype == 0):
        if m.geom_type[g] == GEOM.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else:                                                                                            # its box, and for round shapes that is close enough
            s = m.geom_size[g]
            s = [s[0]] * 3 if m.geom_type[g] == GEOM.mjGEOM_SPHERE else [s[0], s[0], s[1]] if m.geom_type[g] == GEOM.mjGEOM_CYLINDER else s
            v = np.array([[a, b, c] for a in (-s[0], s[0]) for b in (-s[1], s[1]) for c in (-s[2], s[2])])
        v = (d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T - d.xpos[1]) @ d.xmat[1].reshape(3, 3) @ TO_Y_UP
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    return lo, hi
