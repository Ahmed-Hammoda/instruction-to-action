"""Things for the real cases (cases.py): boxes to fill, a pin to put parts on, a device with a battery, a pipe with a valve,
a panel with buttons and a toolbox. Made like the objects of parts.py, but some have parts that move.
"""
import mujoco
import numpy as np

from ita_sim.parts import BRASS, BRIGHT, INK, KRAFT, MODELS, PAPER, STEEL, VIVID, circle, polygon, printed, rounded
from ita_sim.shapes import ALU, DARK, GREEN, RED, SOFT, WHITE, YELLOW

BOX = (0.33, 0.25, 0.085)                          # inside of the boxes to fill
WELL = 0.026                                       # how deep a battery goes into the device
COLOURS = {"green": (0.05, 0.62, 0.20), "red": (0.85, 0.06, 0.05), "blue": (0.05, 0.25, 0.80), "yellow": (0.95, 0.75, 0.05)}
OPEN, CLOSED = 0.0, np.pi / 2                      # the lever of the valve


def _walls(p, x, y, h, t, look, **paint):
    """An open box: x, y inside, t thick, floor included."""
    for pos, size in [((0, 0, t / 2), (x + 2 * t, y + 2 * t, t))] + [((s * (x + t) / 2, 0, h / 2), (t, y + 2 * t, h)) for s in (-1, 1)] \
            + [((0, s * (y + t) / 2, h / 2), (x, t, h)) for s in (-1, 1)]:
        p.box(pos, size, look, **paint)
        p.feel_box(pos, size)


def carton(p, rng, i):
    x, y, h = BOX
    look = tuple(np.array([KRAFT, (0.80, 0.64, 0.45), (0.64, 0.47, 0.30), KRAFT][i % 4]) * rng.uniform(0.94, 1.06))
    _walls(p, x, y, h, 0.004, look, shine=0.05)
    inner = tuple(0.88 * np.array(look))
    for s in (-1, 1):                                                      # the four flaps hang open
        a, long = rng.uniform(0.9, 1.25), 0.065
        for side in "xy":
            at = np.array([x / 2 + 0.004 + long / 2 * np.sin(a), 0, h - long / 2 * np.cos(a) * 0.9])
            wide, turn = (y if side == "x" else x), (0 if s > 0 else np.pi) + (0 if side == "x" else np.pi / 2)
            if side == "y":
                at[0] += (y - x) / 2
            q, tilt, z = np.zeros(4), np.array([np.cos((np.pi - a) / 2), 0, np.sin((np.pi - a) / 2), 0]), np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)])
            mujoco.mju_mulQuat(q, z, tilt)
            c, w = np.cos(turn), np.sin(turn)
            p.box((c * at[0], w * at[0], at[2]), (0.003, wide - 0.004, long), inner, quat=list(q), shine=0.05)
    p.label((0, -y / 2 - 0.0046, h / 2), 0.09, 0.055, -np.pi / 2, printed(rng, 0.09, 0.055, PAPER, VIVID[i]))


def red_box(p, rng, i):
    x, y, h = BOX
    look = [(0.80, 0.06, 0.05), (0.72, 0.05, 0.06), (0.88, 0.10, 0.07), (0.78, 0.04, 0.10)][i % 4]
    _walls(p, x, y, h, 0.005, look, shine=0.6)
    X, Y = x + 0.010, y + 0.010
    p.loft([rounded(X, Y, 0.012, h - 0.012), rounded(X + 0.022, Y + 0.022, 0.018, h - 0.012), rounded(X + 0.022, Y + 0.022, 0.018, h), rounded(X - 0.008, Y - 0.008, 0.008, h)],
           look, closed=True, shine=0.6)
    for s in (-1, 1):
        p.box((0, s * (y / 2 + 0.0055), 0.5 * h), (0.10, 0.002, 0.035), PAPER)
        for k in (-1, 1):                                                  # a cross: not good
            p.box((0, s * (y / 2 + 0.0068), 0.5 * h), (0.034, 0.001, 0.006), look, quat=[np.cos(k * np.pi / 8), 0, np.sin(k * np.pi / 8), 0])


def pin(p, rng, i):
    """A steel plate with an upright pin. Half of them have a small rim on which the part comes to rest."""
    side, thick, r, h = rng.uniform(0.11, 0.14), 0.014, 0.0088, 0.062
    p.round_box((0, 0, thick / 2), (side, side, thick), 0.012, [(0.20, 0.32, 0.50), DARK, STEEL, (0.62, 0.12, 0.10)][i % 4], edge=0.002)
    p.feel_box((0, 0, thick / 2), (side, side, thick))
    for u in (-1, 1):
        for v in (-1, 1):
            p.lathe([(0.0065, thick), (0.0065, thick + 0.004), (0.0045, thick + 0.0055)], BRIGHT, n=6, pos=(u * (side / 2 - 0.014), v * (side / 2 - 0.014), 0))
    top = thick + h
    p.lathe([(0.016, thick), (0.016, thick + 0.004), (r, thick + 0.004), (r, top - 0.010), (0.35 * r, top)], BRIGHT, shine=0.9)
    p.feel_round(0.016, thick, thick + 0.004)
    p.feel_round(r, thick, top - 0.010)
    p.feel_hull(np.r_[circle(r, top - 0.010, 12), circle(0.35 * r, top, 12)])


def device(p, rng, i):
    """A measuring device with a round place for one battery."""
    x, y, h = rng.uniform(0.17, 0.20), rng.uniform(0.11, 0.13), 0.048
    look, at = [(0.95, 0.75, 0.05), (0.20, 0.23, 0.27), (0.85, 0.35, 0.06), (0.20, 0.40, 0.62), WHITE, (0.55, 0.12, 0.10), (0.20, 0.45, 0.30), SOFT][i], -x / 2 + 0.048
    hole = 0.0190
    a = np.r_[np.linspace(0, 2 * np.pi, 48, endpoint=False), [np.arctan2(v * (y / 2 - 0.001), u * (x / 2 - 0.001) - at) % (2 * np.pi) for u in (-1, 1) for v in (-1, 1)]]
    a = np.sort(a)                                                         # the corners of the outside too, seen from the hole
    ring = [np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), z)] for r, z in ((hole + 0.0035, h), (hole, h - 0.005), (hole, h - WELL))]
    out = []
    for t in a:
        d = np.array([np.cos(t), np.sin(t)])
        lim = [((x / 2 - 0.001) - at) / d[0] if d[0] > 1e-9 else ((-x / 2 + 0.001) - at) / d[0] if d[0] < -1e-9 else 9, (y / 2 - 0.001) / abs(d[1]) if abs(d[1]) > 1e-9 else 9]
        out.append([*(min(lim) * d), 0])
    out = np.array(out)
    lift = lambda q, z, k=1.0: np.c_[q[:, :2] * k, np.full(len(q), z)]
    p.loft([lift(out, 0), lift(out, h - 0.002), lift(out, h, 0.985), *ring], look, pos=(at, 0, 0), shine=0.5)
    p.lathe([(hole - 0.001, h - WELL), (hole - 0.001, h - WELL + 0.0006), (0.004, h - WELL + 0.0016)], BRASS, pos=(at, 0, 0))
    mid, wide = at + hole + 0.012, x / 2 - (at + hole + 0.012) - 0.010    # a small screen and keys
    p.box((mid + wide / 2, 0.018, h), (wide, 0.048, 0.003), DARK)
    p.box((mid + wide / 2, 0.018, h + 0.0016), (wide - 0.010, 0.038, 0.001), (0.35, 0.75, 0.55), glow=0.5)
    for k in range(4):
        p.box((mid + wide * (k + 0.5) / 4, -0.030, h + 0.001), (0.7 * wide / 4, 0.013, 0.004), [SOFT, DARK, GREEN, RED][k])
    p.feel_box((0, 0, (h - WELL) / 2), (x, y, h - WELL))
    z, deep = h - WELL / 2, WELL
    p.feel_box((at + hole + (x / 2 - at - hole) / 2, 0, z), (x / 2 - at - hole, y, deep))
    p.feel_box((-x / 2 + (at - hole + x / 2) / 2, 0, z), (at - hole + x / 2, y, deep))
    for s in (-1, 1):
        p.feel_box((at, s * (hole + (y / 2 - hole) / 2), z), (2 * hole, y / 2 - hole, deep))
    for k in range(8):                                                     # the corners between the four walls, so that the place is round
        if k % 2:
            t, r = k * np.pi / 4, hole + 0.004
            p.feel_box((at + r * np.cos(t), r * np.sin(t), z), (0.008, 0.016, deep), quat=[np.cos(t / 2), 0, 0, np.sin(t / 2)])
    p.at = (at, 0.0, h)


def pipe_valve(p, rng, i):
    """A piece of pipe on two feet with a ball valve. The lever along the pipe is open, across it is closed."""
    metal, lever = [BRASS, BRIGHT, BRASS, STEEL][i % 4], [RED, (0.05, 0.25, 0.75), RED, YELLOW, RED, GREEN, (0.95, 0.45, 0.05), RED][i]
    pipe, half, z = [(0.72, 0.74, 0.77), (0.80, 0.45, 0.25), (0.10, 0.30, 0.55), (0.60, 0.62, 0.64)][(i // 2) % 4], 0.13, 0.075
    p.round_box((0, 0, 0.006), (0.27, 0.12, 0.012), 0.012, [DARK, SOFT, (0.30, 0.33, 0.37), ALU][i % 4], edge=0.002)
    p.feel_box((0, 0, 0.006), (0.27, 0.12, 0.012))
    p.rod((-half, 0, z), (half, 0, z), 0.0135, pipe, shine=0.7)
    lie = [0.5 ** 0.5, 0, 0.5 ** 0.5, 0]
    p._solid(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0135, half, 0], [0, 0, z], lie)
    for s in (-1, 1):
        p.box((s * 0.100, 0, (z + 0.006) / 2), (0.016, 0.030, z - 0.006), STEEL)
        p.lathe([(0.0185, -0.009), (0.0185, 0.009)], STEEL, pos=(s * 0.100, 0, z), quat=lie)
        p.feel_box((s * 0.100, 0, (z + 0.012) / 2), (0.016, 0.034, z + 0.012))
        a, b = sorted((s * 0.050, s * 0.024))
        p.loft([polygon(6, 0.040, a), polygon(6, 0.040, b)], metal, pos=(0, 0, z), quat=lie, shine=0.7)
    p.lathe([(0.017, -0.026), (0.021, -0.014), (0.022, 0), (0.021, 0.014), (0.017, 0.026)], metal, pos=(0, 0, z), quat=lie, shine=0.7)
    p.feel_box((0, 0, z), (0.100, 0.040, 0.040))
    top = z + 0.036
    p.lathe([(0.009, z), (0.009, top)], metal)
    p.feel_round(0.009, z + 0.02, top)
    h = p.on_moving("lever", (0, 0, top), mujoco.mjtJoint.mjJNT_HINGE, (0, 0, 1), (OPEN, CLOSED), damping=0.05, frictionloss=0.12)
    long = 0.105
    h.round_box((long / 2 - 0.012, 0, 0.004), (long, 0.018, 0.007), 0.008, lever, edge=0.0015)
    h.round_box((0.070, 0, 0.004), (0.055, 0.021, 0.011), 0.009, lever, edge=0.003, shine=0.2)
    h.lathe([(0.0075, 0.006), (0.0075, 0.013), (0.005, 0.0145)], BRIGHT, n=6)
    h.feel_box((long / 2 - 0.012, 0, 0.004), (long, 0.020, 0.011))
    p.grab_at = 0.074


def button_panel(p, rng, i):
    """A control box with three or four buttons and lamps. A button that was pressed lights up."""
    names = [str(c) for c in rng.permutation(list(COLOURS))[:3 + i % 2]]
    if i % 3 == 0 and "green" not in names:
        names[0] = "green"
    n, gap = len(names), 0.062
    x, y, h = n * gap + 0.030, 0.105, 0.060
    look = [(0.75, 0.76, 0.76), (0.95, 0.75, 0.05), (0.28, 0.30, 0.33), (0.86, 0.87, 0.88)][i % 4]
    p.round_box((0, 0, h / 2), (x, y, h), 0.010, look, edge=0.003)
    p.feel_box((0, 0, h / 2), (x, y, h))
    p.round_box((0, 0, h), (x - 0.012, y - 0.012, 0.002), 0.008, tuple(0.8 * np.array(look)), edge=0.0005)
    p.buttons = {}
    for k, c in enumerate(names):
        u = (k - (n - 1) / 2) * gap
        p.lathe([(0.0225, h), (0.0225, h + 0.004), (0.0190, h + 0.005)], ALU, pos=(u, -0.012, 0), shine=0.8)
        b = p.on_moving(f"button_{c}", (u, -0.012, h), mujoco.mjtJoint.mjJNT_SLIDE, (0, 0, -1), (0, 0.008), stiffness=600, damping=8, springref=-0.004)
        paint = b.paint(COLOURS[c], glow=0.05)
        p.buttons[c] = paint
        b.lathe([(0.0175, -0.004), (0.0175, 0.0145), (0.0155, 0.0170), (0.008, 0.0180)], paint)
        b.feel_round(0.0175, 0.0, 0.0175)
        p.box((u, 0.032, h + 0.0012), (0.040, 0.016, 0.0012), PAPER)
        p.box((u - 0.004, 0.032, h + 0.002), (0.024, 0.004, 0.0006), INK)
    p.rod((-0.3 * x, y / 2, 0.02), (-0.3 * x, y / 2 + 0.03, 0.02), 0.008, DARK)


def toolbox(p, rng, i):
    """A box with a lid that stands open. The hinge is at +y."""
    x, y, h, t = rng.uniform(0.24, 0.28), rng.uniform(0.15, 0.17), 0.085, 0.005
    look = [(0.78, 0.08, 0.06), (0.08, 0.28, 0.62), (0.25, 0.27, 0.30), (0.95, 0.55, 0.05), (0.10, 0.42, 0.25), (0.70, 0.72, 0.74), (0.85, 0.66, 0.08), (0.16, 0.17, 0.19)][i]
    dark = tuple(0.55 * np.array(look))
    _walls(p, x, y, h, t, look, shine=0.5)
    p.box((0, 0, t + 0.0005), (x - 0.001, y - 0.001, 0.001), dark)
    for _ in range(4):                                                     # tools inside
        u, long = rng.uniform(-0.32, 0.32) * x, rng.uniform(0.08, 0.12)
        p.box((u, rng.uniform(-0.01, 0.01), 0.018), (0.012, long, 0.010), BRIGHT, shine=0.8)
        p.box((u, 0.3 * long, 0.021), (0.020, 0.05, 0.018), VIVID[rng.integers(8)])
    Y = y + 2 * t
    lid = p.on_moving("lid", (0, Y / 2, h + 0.002), mujoco.mjtJoint.mjJNT_HINGE, (1, 0, 0), (-1.85, 0.0), damping=0.06, frictionloss=0.02)
    lid.round_box((0, -Y / 2, 0.009), (x + 2 * t + 0.004, Y + 0.004, 0.018), 0.008, look, edge=0.004, shine=0.5)
    lid.feel_box((0, -Y / 2, 0.009), (x + 2 * t + 0.004, Y + 0.004, 0.018))
    for s in (-1, 1):
        lid.box((s * 0.3 * x, -Y - 0.004, 0.0), (0.024, 0.006, 0.030), BRIGHT, shine=0.8)       # clips
        lid.box((s * 0.045, -Y / 2, 0.025), (0.010, 0.018, 0.018), DARK)
    lid.box((0, -Y / 2, 0.036), (0.110, 0.022, 0.010), DARK)
    p.lid = (Y, x)


NEST = (0.112, 0.082, 0.012)                       # inside of the place for a part in the machine and in the tester
SMALL = (0.15, 0.12, 0.055)                        # inside of the small boxes
KIT = 0.088                                        # from place to place in the kit tray
RACK = (0.070, 0.080, 0.050)                       # from hole to hole along and across, and how deep they are


def _press(p, name, at, look):
    """A button that goes down 8 mm."""
    x, y, h = at
    p.lathe([(0.0225, h), (0.0225, h + 0.004), (0.0190, h + 0.005)], ALU, pos=(x, y, 0), shine=0.8)
    b = p.on_moving(name, (x, y, h), mujoco.mjtJoint.mjJNT_SLIDE, (0, 0, -1), (0, 0.008), stiffness=600, damping=8, springref=-0.004)
    paint = b.paint(look, glow=0.05)
    b.lathe([(0.0175, -0.004), (0.0175, 0.0145), (0.0155, 0.0170), (0.008, 0.0180)], paint)
    b.feel_round(0.0175, 0.0, 0.0175)
    return paint


def _nest(p, x, z, look):
    """Four low walls around the place for the part, on top of height z."""
    a, b, h = NEST
    p.box((x, 0, z + 0.0006), (a, b, 0.0012), (0.10, 0.11, 0.12))
    for pos, size in [((x + s * (a / 2 + 0.005), 0, z + h / 2), (0.010, b + 0.020, h)) for s in (-1, 1)] + [((x, s * (b / 2 + 0.005), z + h / 2), (a, 0.010, h)) for s in (-1, 1)]:
        p.round_box(pos, size, 0.002, look, edge=0.001, shine=0.7)
        p.feel_box(pos, size)


def machine(p, rng, i):
    """A small milling machine: a place for the part, a cover that slides over it, a green start button and a lamp."""
    look = [(0.90, 0.91, 0.92), (0.20, 0.42, 0.62), (0.82, 0.84, 0.80), (0.95, 0.75, 0.05), (0.30, 0.33, 0.37), (0.80, 0.30, 0.10), (0.25, 0.50, 0.36), (0.88, 0.88, 0.86)][i]
    x, y, z, back = 0.345, 0.150, 0.022, 0.060
    p.round_box((0, 0, z / 2), (x, y, z), 0.008, DARK, edge=0.002)
    p.feel_box((0, 0, z / 2), (x, y, z))
    h = 0.092
    p.round_box((0, y / 2 + back / 2, h / 2), (x, back, h), 0.008, look, edge=0.003, shine=0.4)
    p.feel_box((0, y / 2 + back / 2, h / 2), (x, back, h))
    p.nest = (-x / 2 + 0.080, 0.0, z)
    _nest(p, p.nest[0], z, STEEL)
    p.rod((-x / 2 + 0.010, y / 2 - 0.008, 0.086), (x / 2 - 0.010, y / 2 - 0.008, 0.086), 0.004, BRIGHT, shine=0.9)
    p.start = (p.nest[0] - 0.040, y / 2 + back / 2, h)
    p.lit = _press(p, "start", p.start, (0.05, 0.62, 0.20))
    u = p.start[0] + 0.055
    p.lathe([(0.012, h), (0.012, h + 0.006)], ALU, pos=(u, y / 2 + back / 2, 0))
    p.lamp = p.paint((0.95, 0.62, 0.05), glow=0.05)
    p.lathe([(0.010, h + 0.006), (0.010, h + 0.022), (0.006, h + 0.027)], p.lamp, pos=(u, y / 2 + back / 2, 0))
    p.box((0.06, y / 2 - 0.0008, 0.055), (0.10, 0.002, 0.035), (0.35, 0.75, 0.55), glow=0.4)
    long, wide, top, thick = 0.140, 0.122, 0.074, 0.004
    p.way = 0.172                                                          # how far the cover slides, 0 is open
    c = p.on_moving("cover", (x / 2 - long / 2 - 0.004, 0, z), mujoco.mjtJoint.mjJNT_SLIDE, (-1, 0, 0), (0, p.way), damping=6, frictionloss=1.2)
    glass = (0.55, 0.75, 0.85, 0.35)
    for pos, size, k in [((0, 0, top - z - thick / 2), (long, wide, thick), glass)] + [((0, s * (wide / 2 - thick / 2), (top - z) / 2 + 0.001), (long, thick, top - z - 0.004), glass) for s in (-1, 1)]:
        c.box(pos, size, k, shine=0.9)
        c.feel_box(pos, size)
    for s in (-1, 1):
        c.box((s * (long / 2 - 0.004), 0, top - z + 0.001), (0.008, wide + 0.002, 0.004), look)
    c.round_box((0, 0, top - z + 0.018), (0.014, 0.070, 0.036), 0.004, [RED, DARK, RED, DARK][i % 4], edge=0.002)
    c.feel_box((0, 0, top - z + 0.018), (0.014, 0.070, 0.036))
    p.handle = (x / 2 - long / 2 - 0.004, 0.0, top + 0.018)


def tester(p, rng, i):
    """A test station: a place for the part, a blue button and two lamps for good and bad."""
    look = [(0.86, 0.87, 0.88), (0.22, 0.25, 0.30), (0.93, 0.90, 0.82), (0.24, 0.42, 0.60)][i % 4]
    x, y, z = 0.235, 0.120, 0.030
    p.round_box((0, 0, z / 2), (x, y, z), 0.008, look, edge=0.002)
    p.feel_box((0, 0, z / 2), (x, y, z))
    p.nest = (-x / 2 + 0.074, 0.0, z)
    _nest(p, p.nest[0], z, ALU)
    p.start = (x / 2 - 0.040, -0.024, z)
    p.lit = _press(p, "start", p.start, (0.05, 0.25, 0.80))
    p.round_box((0, y / 2 + 0.018, 0.035), (x, 0.036, 0.070), 0.006, look, edge=0.002)
    p.feel_box((0, y / 2 + 0.018, 0.035), (x, 0.036, 0.070))
    p.lamps = {}
    for s, c, k in ((-1, "green", (0.03, 0.28, 0.08)), (1, "red", (0.32, 0.03, 0.03))):
        p.lathe([(0.020, 0.070), (0.020, 0.073)], ALU, pos=(s * 0.055, y / 2 + 0.018, 0))
        p.lamps[c] = p.paint(k)
        p.lathe([(0.017, 0.073), (0.016, 0.083), (0.010, 0.089), (0.001, 0.091)], p.lamps[c], pos=(s * 0.055, y / 2 + 0.018, 0), shine=0.9)


def _small_box(look):
    def make(p, rng, i):
        x, y, h = SMALL
        c = tuple(np.array(look) * rng.uniform(0.85, 1.1))
        _walls(p, x, y, h, 0.004, c, shine=0.6)
        p.loft([rounded(x + 0.008, y + 0.008, 0.008, h - 0.008), rounded(x + 0.022, y + 0.022, 0.012, h - 0.008), rounded(x + 0.022, y + 0.022, 0.012, h), rounded(x - 0.002, y - 0.002, 0.006, h)], c, closed=True, shine=0.6)
        for s in (-1, 1):
            p.box((0, s * (y / 2 + 0.0045), 0.45 * h), (0.06, 0.001, 0.024), PAPER)
    return make


def kit_tray(p, rng, i):
    """A tray with four places, for one part each."""
    look, a, h, t = [(0.18, 0.20, 0.23), (0.10, 0.28, 0.60), (0.75, 0.76, 0.78), (0.92, 0.55, 0.08), (0.10, 0.45, 0.35), (0.55, 0.12, 0.12), (0.90, 0.91, 0.92), (0.35, 0.30, 0.50)][i], 2 * KIT + 0.004, 0.018, 0.004
    p.round_box((0, 0, t / 2), (a, a, t), 0.006, look, edge=0.001)
    p.feel_box((0, 0, t / 2), (a, a, t))
    for k in (-1, 0, 1):
        for size, pos in (((a, t, h), (0, k * KIT, h / 2)), ((t, a, h), (k * KIT, 0, h / 2))):
            p.round_box(pos, size, 0.0015, look, edge=0.0008)
            p.feel_box(pos, size)
    for u in (-1, 1):
        for v in (-1, 1):
            p.lathe([(0.026, t), (0.026, t + 0.0006)], tuple(0.6 * np.array(look) + 0.25), pos=(u * KIT / 2, v * KIT / 2, 0))


def rack(p, rng, i):
    """A rack with six holes for sample tubes."""
    look, (a, b, deep), r, low = [(0.90, 0.92, 0.94), (0.15, 0.40, 0.75), (0.92, 0.55, 0.08), (0.75, 0.77, 0.80)][i % 4], RACK, 0.0180, 0.006
    x, y, h = 2 * a + 0.056, b + 0.056, deep + low
    p.round_box((0, 0, low / 2), (x, y, low), 0.006, look, edge=0.001)
    p.feel_box((0, 0, low / 2), (x, y, low))
    p.holes = [(u * a, v * b / 2, h) for v in (1, -1) for u in (-1, 0, 1)]
    for u, v, _ in p.holes:                                                # a round sleeve with a wide mouth
        p.lathe([(r + 0.0060, low), (r + 0.0060, h), (r + 0.0025, h), (r, h - 0.004), (r, low)], look, pos=(u, v, 0), shine=0.6)
        for k in range(12):
            t, m = k * np.pi / 6, r + 0.003
            p.feel_box((u + m * np.cos(t), v + m * np.sin(t), low + deep / 2), (0.006, 0.0115, deep), quat=[np.cos(t / 2), 0, 0, np.sin(t / 2)])
    for z in (h - 0.008,):
        p.box((0, 0, z), (x, 0.012, 0.006), look)
        for v in (-1, 1):
            p.box((0, v * (b / 2 + r + 0.006), z), (x, 0.004, 0.012), look)
    for s in (-1, 1):
        p.box((s * (x / 2 - 0.002), 0, h / 2), (0.004, y - 0.02, h), look)
        p.feel_box((s * (x / 2 - 0.002), 0, h / 2), (0.004, y - 0.02, h))


def pallet(p, rng, i):
    """A small wooden pallet."""
    x, y = 0.24, 0.19
    wood = tuple(np.array([(0.72, 0.54, 0.34), (0.62, 0.46, 0.30), (0.80, 0.66, 0.46), (0.52, 0.40, 0.28)][i % 4]) * rng.uniform(0.94, 1.06))
    for s in (-1, 0, 1):
        p.box((0, s * (y / 2 - 0.012), 0.009), (x, 0.024, 0.018), tuple(0.85 * np.array(wood)), shine=0.1)
    n = 6
    for k in range(n):
        p.round_box((-x / 2 + 0.018 + k * (x - 0.036) / (n - 1), 0, 0.022), (0.034, y, 0.008), 0.001, tuple(np.array(wood) * rng.uniform(0.92, 1.08)), edge=0.0008, shine=0.1)
    p.feel_box((0, 0, 0.013), (x, y, 0.026))


MAKE = {"box": carton, "red box": red_box, "pin": pin, "device": device, "pipe valve": pipe_valve, "button panel": button_panel, "toolbox": toolbox,
        "machine": machine, "tester": tester, "green bin": _small_box((0.06, 0.50, 0.20)), "red bin": _small_box((0.80, 0.07, 0.06)), "kit tray": kit_tray,
        "rack": rack, "pallet": pallet}
assert MODELS == 8
