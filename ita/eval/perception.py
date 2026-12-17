"""Step 36: WHERE is an object / a place? - from the fixed front camera only (colour + depth + object masks).

One picture of the front camera ("agentview", fixed, sees the whole table) is rendered with
    depth  : distance of every pixel (a depth camera on a real robot)
    masks  : which object every pixel belongs to (here the simulator's renderer; on a real robot a text-prompted
             detector + segmenter, e.g. GroundingDINO + SAM, gives the same mask from the object's name)
Every pixel of an object is turned into a 3D point (pinhole camera model: focal length from the field of view,
camera pose from the scene), and the object's position is the median of its points (top = a high percentile of
their heights). Nothing here reads object positions from the simulator: only the camera.

Checked in the main kitchen (start 0): estimated vs true table position, error 0.0-1.9 cm.

    look = camera_look(env)                         # one picture: 3D point + object of every pixel
    pos = locate(env, look, "cream_cheese_1")       # (x, y, z_top) or None if not visible
    pos = locate(env, look, "flat_stove_1_cook_region")   # places: the object that owns the region
"""

from __future__ import annotations

import numpy as np


def _read(ctx, width: int, height: int):
    """robosuite's MjRenderContext.read_pixels with segmentation, fixed for numpy 2 (uint8 overflow in robosuite 1.4)."""
    import mujoco
    viewport = mujoco.MjrRect(0, 0, width, height)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    depth = np.empty((height, width), dtype=np.float32)
    mujoco.mjr_readPixels(rgb=rgb, depth=depth, viewport=viewport, con=ctx.con)
    return rgb, depth


def camera_look(env, camera: str = "agentview", size: int = 256) -> dict:
    """Render the camera once with depth and segmentation; return per-pixel world points and owner bodies."""
    import mujoco
    sim = env.sim
    ctx = sim._render_context_offscreen
    M, D = sim.model._model, sim.data._data
    cid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    # depth: a normal render
    ctx.render(width=size, height=size, camera_id=cid, segmentation=False)
    _, zbuf = _read(ctx, size, size)
    # segmentation: render with id colours
    ctx.render(width=size, height=size, camera_id=cid, segmentation=True)
    rgb, _ = _read(ctx, size, size)
    seg = rgb[:, :, 0].astype(np.int64) + rgb[:, :, 1].astype(np.int64) * 256 + rgb[:, :, 2].astype(np.int64) * 65536
    ngeom = ctx.scn.ngeom
    seg[seg >= ngeom + 1] = 0
    ids = np.full((ngeom + 1, 2), -1, dtype=np.int64)
    for i in range(ngeom):
        g = ctx.scn.geoms[i]
        if g.segid != -1:
            ids[g.segid + 1] = (g.objtype, g.objid)
    seg = ids[seg]                                                    # (H, W, 2): object type, object id
    # OpenGL images are bottom-up; z-buffer -> metric depth
    seg, zbuf = seg[::-1], zbuf[::-1]
    extent = M.stat.extent
    near, far = M.vis.map.znear * extent, M.vis.map.zfar * extent
    depth = near / (1 - zbuf * (1 - near / far))
    # pixels -> camera frame -> world (MuJoCo camera looks along -z, y up)
    f = (size / 2) / np.tan(np.deg2rad(M.cam_fovy[cid]) / 2)
    v, u = np.mgrid[0:size, 0:size]
    pc = np.stack([(u + 0.5 - size / 2) * depth / f, -(v + 0.5 - size / 2) * depth / f, -depth], -1)
    pw = pc @ D.cam_xmat[cid].reshape(3, 3).T + D.cam_xpos[cid]
    geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    body = np.full((size, size), -1, dtype=np.int64)
    body[geom] = M.geom_bodyid[seg[..., 1][geom]]
    root = np.full((size, size), -1, dtype=np.int64)
    root[geom] = M.body_rootid[body[geom]]
    return {"points": pw, "body": body, "root": root, "model": M}


def _owner(env, name: str) -> tuple[str, str | None]:
    """Object or region name -> (object whose pixels to use, sub-body for a region or None).
    'flat_stove_1_cook_region' -> ('flat_stove_1', 'flat_stove_1_burner'-like part), 'plate_1' -> ('plate_1', None)."""
    E = env
    if name in E.objects_dict or name in getattr(E, "fixtures_dict", {}):
        return name, None
    for obj in list(E.objects_dict) + list(getattr(E, "fixtures_dict", {})):
        if name.startswith(obj + "_"):
            return obj, name[len(obj) + 1:]
    return name, None


# Desk caddy compartments: centre offsets (x, y) in the caddy's own frame (measured once from the object model;
# identical in all study scenes).
CADDY_OFFSETS = {"front": (-0.031, -0.001), "back": (0.034, -0.001), "left": (0.006, 0.146), "right": (0.006, -0.143)}


def object_points(look: dict, name: str) -> np.ndarray:
    """All 3D points the camera sees of object `name` (its whole body tree)."""
    import mujoco
    M = look["model"]
    bid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, name + "_main")
    return look["points"][look["root"] == bid] if bid >= 0 else np.zeros((0, 3))


def object_shape(look: dict, name: str, min_pixels: int = 25) -> tuple[float, float] | None:
    """Step 36: (yaw of the object's LONG axis in the table plane, long / short ratio) from the camera: principal axes of
    the points of its top face. None if (almost) not visible."""
    pts = object_points(look, name)
    if len(pts) < min_pixels:
        return None
    top = np.percentile(pts[:, 2], 90)
    face = pts[pts[:, 2] > top - 0.012][:, :2]
    if len(face) < min_pixels:
        face = pts[:, :2]
    c = np.cov((face - face.mean(0)).T)
    w, v = np.linalg.eigh(c)                                     # ascending eigenvalues
    major = v[:, 1]
    ratio = float(np.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12)))
    return float(np.arctan2(major[1], major[0])), ratio


def locate(env, look: dict, name: str, min_pixels: int = 15) -> np.ndarray | None:
    """(x, y, z_top) of an object or a place, from the camera picture only. None if (almost) not visible.
    Places (regions) use the pixels of the object that owns them; for a region on top of something (cabinet top,
    stove cook region) the highest part of that object is used."""
    import mujoco
    M = look["model"]
    owner, part = _owner(env, name)
    bid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, owner + "_main")
    if bid < 0:
        return None
    pts = look["points"][look["root"] == bid]
    # a place on a fixture with named parts: use only that part (stove -> its burner, cabinet top -> its top panel)
    key = {"cook_region": "burner"}           # (a cabinet's "cabinet_top" body is its top DRAWER: not used)
    kw = next((v for k, v in key.items() if part is not None and part.endswith(k)), None)
    if kw is not None:
        sub = [b for b in range(M.nbody) if M.body_rootid[b] == bid
               and kw in (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
        sp = look["points"][np.isin(look["body"], sub)] if sub else np.zeros((0, 3))
        if len(sp) >= min_pixels:
            pts = sp
    if part is not None and part.endswith("contain_region") and "caddy" in owner:   # caddy compartments
        # The caddy is one mask, so a compartment = camera centre of the caddy + the compartment's fixed offset in the
        # caddy's own frame (object geometry, like knowing its size). Orientation: the camera's long axis snapped to a
        # right angle; the 180-degree ambiguity (the caddy is left-right symmetric) is resolved by assuming it faces
        # the robot as in every LIBERO study scene (yaw 180 deg).
        side = part.split("_")[0]
        if len(pts) < min_pixels or side not in CADDY_OFFSETS:
            return None
        c = np.median(pts[:, :2], axis=0)
        shp = object_shape(look, owner)
        yaw = np.pi
        if shp is not None:
            y0 = shp[0] - np.pi / 2                          # long axis = the caddy's own y axis
            y0 = np.round(y0 / (np.pi / 2)) * (np.pi / 2)    # snap to a right angle
            yaw = min((y0, y0 + np.pi), key=lambda y: abs(np.angle(np.exp(1j * (y - np.pi)))))
        off = np.array(CADDY_OFFSETS[side])
        cs, sn = np.cos(yaw), np.sin(yaw)
        xy = c + np.array([cs * off[0] - sn * off[1], sn * off[0] + cs * off[1]])
        return np.array([xy[0], xy[1], np.percentile(pts[:, 2], 90)])
    if len(pts) < min_pixels:
        return None
    xy = np.median(pts[:, :2], axis=0)
    near = pts[np.linalg.norm(pts[:, :2] - xy, axis=1) < 0.15]                     # drop stray edge pixels
    pts = near if len(near) >= min_pixels else pts
    if part is not None and (part.endswith("top_side") or part.endswith("cook_region") or part.endswith("top_region")):
        top = np.percentile(pts[:, 2], 90)                                          # the upper surface
        upper = pts[pts[:, 2] > top - 0.02]
        xy = np.median(upper[:, :2], axis=0)
        return np.array([xy[0], xy[1], top])
    return np.array([xy[0], xy[1], np.percentile(pts[:, 2], 90)])
