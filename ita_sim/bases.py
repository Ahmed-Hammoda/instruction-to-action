"""What an arm stands on: a bolted steel stand, a cabinet or a frame on wheels, or a mobile robot.

The arm is always fixed to the floor in the simulation, like a real base that is bolted down or has its brakes on.
"""
import mujoco
import numpy as np

from ita_sim.shapes import ALU, BOLT, DARK, GLOW, GREEN, RED, RUBBER, SOFT, SOLID, STEEL, WHITE, YELLOW, Maker, yaw_quat

BACK = -0.13                                       # on wheels the arm stands near the front edge, most of the base is behind it
# free floor that a base needs in front of the arm, behind it and to each side, and its lowest height, in metres
NEEDS = {"cabinet": (0.19, 0.45, 0.27, 0.48), "frame": (0.18, 0.44, 0.27, 0.48), "mobile": (0.24, 0.50, 0.26, 0.45)}
BASES = ("stand", *NEEDS)


def fits(room_map, spot, base: str, top: float) -> bool:
    """Is the floor free where this base would be?"""
    if base == "stand":
        return True
    front, back, side, low = NEEDS[base]
    if top - spot.ground < low:
        return False
    x, y = np.meshgrid(np.linspace(-back, front, 24), np.linspace(-side, side, 18))
    c, s = np.cos(spot.yaw), np.sin(spot.yaw)
    ij = room_map.cell(spot.base[:2] + np.stack([c * x - s * y, s * x + c * y], -1).reshape(-1, 2))
    return bool(((ij >= 0) & (ij < room_map.floor.shape)).all() and room_map.floor[tuple(ij.T)].all())


def add_base(spec, spot, top: float, base: str, prefix: str, small: bool, free: float):
    """top: height of its upper side. small: for an arm on a table. free: radius of the free floor, limits the plate of the stand."""
    body = spec.worldbody.add_body(name=prefix + "pedestal", pos=[*spot.base[:2], spot.ground], quat=yaw_quat(spot.yaw))
    m, high = Maker(spec, body, prefix + "pedestal_"), top - spot.ground - 0.002
    if base == "stand":
        _stand(m, high, small, free)
    else:
        dict(cabinet=_cabinet, frame=_frame, mobile=_mobile)[base](m, high)


def _tube(m, r, a, b):
    """The part of the stand that takes part in the physics."""
    g = m.body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, max((b - a) / 2, 0.005), 0], pos=[0, 0, (a + b) / 2], mass=1e-8, **SOLID)
    g.name = m.name("tube")


def _stand(m, high, small, free):
    """A wide plate bolted to the floor, ribs, a tube and a mounting plate."""
    tube, foot, plate = (0.04, min(free, 0.09), 0.008) if small else (0.07, float(np.clip(free, 0.17, 0.27)), 0.02)
    m.rod((0, 0, 0.001), (0, 0, high), tube, STEEL)
    _tube(m, tube, 0.001, high)
    if high < 4 * plate:
        return
    m.rod((0, 0, 0.001), (0, 0, plate), foot, DARK)
    m.rod((0, 0, high - 0.8 * plate), (0, 0, high), 1.6 * tube, DARK)
    rib, thick = min(0.45 * high, 1.6 * foot), 0.3 * plate
    corners = [[r, s * thick, h] for s in (-1, 1) for r, h in ((0.8 * tube, 0), (0.88 * foot, 0), (0.88 * foot, 0.06 * rib), (tube, rib), (0.8 * tube, rib))]
    for k in range(6):
        a = np.pi / 6 + k * np.pi / 3
        m.hull((0, 0, plate), corners, STEEL, yaw_quat(a))
        x, y = 0.82 * foot * np.cos(a + np.pi / 6), 0.82 * foot * np.sin(a + np.pi / 6)
        m.rod((x, y, plate), (x, y, 1.5 * plate), 0.05 * foot, BOLT)


def _cabinet(m, high):
    """A white cabinet with drawers and a handle, on four wheels."""
    for x in (BACK - 0.24, BACK + 0.24):
        for y in (-0.2, 0.2):
            m.wheel(x, y)
    m.round_box((BACK, 0, 0.145), (0.62, 0.52, 0.03), 0.04, DARK)
    m.round_box((BACK, 0, (0.16 + high - 0.036) / 2), (0.60, 0.50, high - 0.196), 0.045, WHITE)
    m.round_box((BACK, 0, high - 0.018), (0.63, 0.53, 0.034), 0.05, DARK)
    m.block((BACK, 0, (0.13 + high) / 2), (0.62, 0.52, high - 0.132))
    m.rod((0, 0, high - 0.002), (0, 0, high), 0.11, ALU)
    low, up = 0.175, high - 0.085
    n = max(1, round((up - low) / 0.18))
    for side in (-1, 1):
        for k in range(n):
            a, b = low + (up - low) * k / n, low + (up - low) * (k + 1) / n
            m.box((BACK, side * 0.2505, (a + b) / 2), (0.47, 0.006, b - a - 0.016), SOFT)
            m.box((BACK, side * 0.255, b - 0.034), (0.16, 0.012, 0.012), DARK)
        m.box((BACK, side * 0.2505, high - 0.066), (0.47, 0.004, 0.012), GLOW, glow=0.9)
    z = high - 0.13
    for y in (-0.17, 0.17):
        m.rod((BACK - 0.29, y, z - 0.04), (BACK - 0.315, y, z), 0.010, ALU)
    m.rod((BACK - 0.315, -0.18, z), (BACK - 0.315, 0.18, z), 0.013, DARK)


def _frame(m, high):
    """A frame of aluminium profiles with a controller box inside, on four wheels."""
    x0, x1, y0, y1, w = BACK - 0.27, BACK + 0.27, -0.23, 0.23, 0.04
    for x in (x0, x1):
        for y in (y0, y1):
            m.wheel(x, y)
            m.box((x, y, (0.13 + high - 0.03) / 2), (w, w, high - 0.16), ALU)
            for q in (-1, 1):                                                  # the slots of the profiles
                m.box((x + q * 0.0195, y, (0.15 + high) / 2 - 0.03), (0.0024, 0.01, high - 0.25), STEEL)
                m.box((x, y + q * 0.0195, (0.15 + high) / 2 - 0.03), (0.01, 0.0024, high - 0.25), STEEL)
    for z in (0.17, high - 0.05):
        for y in (y0, y1):
            m.box((BACK, y, z), (0.50, w, w), ALU)
        for x in (x0, x1):
            m.box((x, 0, z), (w, 0.42, w), ALU)
    m.box((BACK, 0, 0.195), (0.53, 0.45, 0.01), DARK)
    box = min(0.17, high - 0.29)
    m.round_box((BACK - 0.02, 0, 0.202 + box / 2), (0.38, 0.32, box), 0.015, SOFT)
    for side in (-1, 1):
        m.box((BACK - 0.02, side * 0.161, 0.202 + 0.7 * box), (0.22, 0.004, 0.26 * box), DARK)
        m.box((BACK + 0.12, side * 0.162, 0.202 + 0.7 * box), (0.02, 0.004, 0.02), GREEN, glow=0.9)
    m.round_box((BACK, 0, high - 0.015), (0.60, 0.52, 0.029), 0.02, STEEL, edge=0.003)
    m.block((BACK, 0, (0.13 + high) / 2), (0.60, 0.52, high - 0.132))
    m.rod((0, 0, high - 0.002), (0, 0, high), 0.11, ALU)


def _mobile(m, high):
    """A driving robot with a tower for the arm."""
    for x in (BACK - 0.25, BACK + 0.25):
        for y in (-0.17, 0.17):
            m.wheel(x, y, 0.04, 0.095)
    for y in (-0.235, 0.235):
        m.rod((BACK, y - 0.022, 0.085), (BACK, y + 0.022, 0.085), 0.085, RUBBER)
        m.rod((BACK, y - 0.025, 0.085), (BACK, y + 0.025, 0.085), 0.05, ALU)
    m.round_box((BACK, 0, 0.185), (0.72, 0.50, 0.20), 0.11, WHITE, edge=0.03)
    m.round_box((BACK, 0, 0.115), (0.73, 0.504, 0.056), 0.11, DARK)
    m.round_box((BACK, 0, 0.205), (0.725, 0.505, 0.016), 0.112, GLOW, edge=0.002, glow=0.9)
    m.round_box((BACK + 0.315, 0, 0.30), (0.06, 0.10, 0.036), 0.028, DARK)        # the laser scanner
    m.block((BACK, 0, 0.18), (0.72, 0.50, 0.23))
    tower = high - 0.309
    m.round_box((-0.03, 0, 0.285 + tower / 2), (0.26, 0.26, tower), 0.06, WHITE, edge=0.02)
    m.round_box((-0.03, 0, high - 0.012), (0.28, 0.28, 0.023), 0.065, DARK, edge=0.004)
    m.block((-0.03, 0, (0.285 + high) / 2), (0.26, 0.26, high - 0.289))
    if tower > 0.2:
        for side in (-1, 1):
            m.box((-0.03, side * 0.1305, high - 0.14), (0.15, 0.004, 0.10), DARK)
            m.box((-0.03, side * 0.1325, high - 0.14), (0.132, 0.002, 0.084), GLOW, glow=0.5)
    m.rod((-0.36, 0.10, 0.285), (-0.36, 0.10, 0.31), 0.028, YELLOW)
    m.rod((-0.36, 0.10, 0.31), (-0.36, 0.10, 0.33), 0.020, RED)
