"""Everything that changes how a scene looks: light, colours, and where the camera stands."""
import mujoco
import numpy as np

from ita_sim.robot import PREFIX
from ita_sim.scene import SCENE_CAM, Scene


def vary_look(scene: Scene, rng, strength: float = 1.0):
    """Random light and random tints. strength 0 keeps the room as designed."""
    m, k = scene.m, strength
    warm = 1 + k * rng.uniform(-0.12, 0.12) * np.array([1, 0, -1])
    bright = np.exp(k * rng.uniform(-0.3, 0.35))
    head = m.vis.headlight
    head.ambient[:] = np.clip(head.ambient * bright * warm, 0, 1)
    head.diffuse[:] = np.clip(head.diffuse * np.exp(k * rng.uniform(-0.6, 0.3)) * warm, 0, 1)
    for i in range(m.nlight):
        m.light_diffuse[i] = np.clip(m.light_diffuse[i] * bright * warm * rng.uniform(1 - 0.3 * k, 1 + 0.3 * k), 0, 1)
        m.light_pos[i] += k * rng.uniform(-0.4, 0.4, 3) * [1, 1, 0.3]
    for i in range(m.nmat):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if name.startswith(PREFIX):
            continue
        spread = 0.1 if name.startswith("obj") else 0.3          # objects keep colours close to the real thing
        m.mat_rgba[i, :3] = np.clip(m.mat_rgba[i, :3] * rng.uniform(1 - spread * k, 1 + spread * k, 3), 0, 1)


def _look_at(pos, target):
    back = pos - target
    back = back / np.linalg.norm(back)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    R, q = np.stack([right, np.cross(back, right), back], 1), np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def set_camera(scene: Scene, pos, target, fovy=50.0):
    i, m = scene.m.camera(SCENE_CAM).id, scene.m
    m.cam_pos[i], m.cam_quat[i], m.cam_fovy[i] = pos, _look_at(np.asarray(pos), np.asarray(target)), fovy
    mujoco.mj_forward(m, scene.d)


def place_camera(scene: Scene, rng, must_see, count_pixels, tries: int = 80, min_pixels: int = 40, wide: bool = False, size: float = 1.0) -> bool:
    """Random outside view that really shows every object in must_see. False when there is none.

    count_pixels(objects) -> how many pixels of each object the camera sees now.
    wide: also from the front and from behind the shoulder, lower, higher, nearer and farther away.
    size: of the arm and its objects; the camera of a small arm stands closer.
    """
    m, d, gid = scene.m, scene.d, np.zeros(1, np.int32)
    points = [np.array([*scene.centre(p)[:2], scene.z_range(p)[1] + 0.02]) for p in must_see]
    middle = np.mean(points, 0) + [0, 0, 0.05]
    checks = 0
    for _ in range(tries):
        az = scene.spot.yaw + rng.choice([-1, 1]) * np.radians(rng.uniform(*((0, 160) if wide else (30, 150))))    # beside the arm
        el, dist = np.radians(rng.uniform(*((15, 70) if wide else (22, 55)))), rng.uniform(*((0.5 * size, 1.8 * size) if wide else (0.75, 1.25)))
        pos = middle + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

        def free(t):
            """Nothing between camera and t, looking both ways (a camera inside a wall fails one of them)."""
            there = mujoco.mj_ray(m, d, pos, t - pos, None, 1, -1, gid)
            back = mujoco.mj_ray(m, d, t, pos - t, None, 1, -1, gid)
            return not 0 <= there < 1 and not 0 <= back < 1.05

        if not all(free(t) for t in points):
            continue
        set_camera(scene, pos, middle + rng.uniform(-0.05, 0.05, 3), rng.uniform(42, 58))
        checks += 1
        if min(count_pixels(must_see)) >= min_pixels:
            return True
        if checks >= 8:
            break
    return False
