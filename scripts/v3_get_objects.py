"""Get the objects of version 3 from the open MolmoSpaces copy of Objaverse (models with their authors: ita_sim/library.json).

    python scripts/v3_get_objects.py            # about 400 MB of download into $ITA_ASSETS_DIR/objects/library

Only the listed models are fetched, as pieces of the big archive files. Then each one is made ready for the hand:
it is dropped on a table and kept in the pose in which it comes to rest, and the places where two fingers can hold it
are looked for (from above, with parallel faces, close to its middle). The result is in index.json beside the models.
"""
import argparse
import io
import json
import multiprocessing as mp
import re
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_sim.assets import LIBRARY, UPRIGHT, assets_dir  # noqa: E402

SHARDS = "https://huggingface.co/datasets/allenai/molmospaces/resolve/main/mujoco/objects/objaverse/20260131/shards/{:05d}.tar"
OPEN, LONG, HIGH = 0.068, 0.20, 0.17         # metres: widest grip, longest side, highest object
XML = """<mujoco model="{id}">
  <compiler angle="radian"/>
  <asset>
    <texture type="2d" name="{id}_tex" file="{id}.png"/>
    <material name="{id}_mat" texture="{id}_tex"/>
    <mesh name="{id}_seen" file="{id}.obj" scale="-1 1 1"/>
{meshes}
  </asset>
  <worldbody>
    <body name="{id}">
      <freejoint/>
      <geom name="{id}_seen" type="mesh" mesh="{id}_seen" material="{id}_mat" contype="0" conaffinity="0" mass="1e-08" quat="{q}"/>
{geoms}
    </body>
  </worldbody>
</mujoco>
"""


def fetch(row, to: Path):
    """One model out of a shard, by its place in the file."""
    if any(to.glob("*/*.xml")):
        return
    import zstandard
    a, n = row["offset"], row["size"]
    ask = urllib.request.Request(row.get("url") or SHARDS.format(row["shard"]), headers={"Range": f"bytes={a}-{a + n - 1}", "User-Agent": "python"})
    for t in range(4):
        try:
            raw = urllib.request.urlopen(ask, timeout=60).read()
            break
        except OSError:
            if t == 3:
                raise
    raw = zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    tarfile.open(fileobj=io.BytesIO(raw)).extractall(to, filter="data")


def corners(m, d, seen=False):
    """All corners of the shapes for the physics (or of what is seen) of a model with one object, in the world."""
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] == 0) == seen:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            out.append((d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T, f))
    return out


def rest(file):
    """Let it fall on a table. Returns its rotation there (z up), or None when it does not come to rest."""
    s, o = mujoco.MjSpec(), mujoco.MjSpec.from_file(str(file))
    s.option.timestep, s.option.cone, s.option.impratio = 0.002, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], friction=[0.9, 0.015, 0.002], condim=6)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, UPRIGHT.ravel().astype(float))
    s.attach(o, prefix="o/", frame=s.worldbody.add_frame(quat=q))
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in s.joints):
        s.worldbody.first_body().add_freejoint()
    m = s.compile()
    m.geom_condim[:], m.geom_friction[:] = 6, [0.9, 0.015, 0.002]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.qpos[2] += 0.002 - min(v[:, 2].min() for v, _ in corners(m, d))
    m.dof_damping[:3], m.dof_damping[3:] = 0.01, 3e-4                          # as in scene.py
    R = d.xmat[1].reshape(3, 3).copy()
    for _ in range(16):
        x = d.xipos[1].copy()
        mujoco.mj_step(m, d, 500)
        turned, R = np.arccos(np.clip((np.trace(R.T @ d.xmat[1].reshape(3, 3)) - 1) / 2, -1, 1)), d.xmat[1].reshape(3, 3).copy()
        if turned < 0.01 and np.linalg.norm(d.xipos[1] - x) < 0.001:            # some keep trembling a little
            return R @ UPRIGHT.T
    return None


def points(parts, n=5000, rng=None):
    """Random points of the surface with their normals."""
    rng = rng or np.random.default_rng(0)
    tri = np.concatenate([v[f] for v, f in parts])
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    k = rng.choice(len(tri), n, p=area / area.sum())
    a, b = rng.random((2, n, 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    return tri[k, 0] + a * (tri[k, 1] - tri[k, 0]) + b * (tri[k, 2] - tri[k, 0]), cross[k] / np.maximum(area[k, None], 1e-12)


def holds(p, n, middle, most=6):
    """Ways to hold it: rows (score, x, y, height of the hand above the table, turn of the fingers, width there, room it needs between open fingers). p in metres, table at 0."""
    found, top = [], p[:, 2].max()
    heights = sorted({round(max(0.007, top - g), 4) for g in (0.012, 0.02, 0.03, 0.045, 0.065)} | {0.007 if top < 0.05 else 0.015})
    rng = np.random.default_rng(0)
    for a in np.arange(12) * np.pi / 12:
        c, s = np.cos(a), np.sin(a)
        u, v = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
        out = np.stack([n[:, 0] * c + n[:, 1] * s, -n[:, 0] * s + n[:, 1] * c, n[:, 2]], 1)      # the way each spot looks, seen from the hand
        for z in heights:
            band = (p[:, 2] > z - 0.004) & (p[:, 2] < z + 0.020)
            if band.sum() < 20:
                continue
            for v0 in np.unique(np.r_[-middle[0] * s + middle[1] * c, rng.choice(v[band], 14)]):
                strip = np.abs(v - v0) < 0.011
                e = u[band & strip]
                if len(e) < 12:
                    continue
                lo, hi = e.min(), e.max()
                if not 0.004 < hi - lo < OPEN:
                    continue
                mid = (lo + hi) / 2
                column = (np.abs(v - v0) < 0.015) & (p[:, 2] > z - 0.006)
                wide = np.abs(u[column] - mid).max()
                if wide > 0.0405 or ((p[:, 2] > z + 0.085) & (np.abs(u - mid) < 0.07) & (np.abs(v - v0) < 0.045)).any():
                    continue
                here = band & strip
                # where each finger touches first, the surface must look straight at it; otherwise the object is squeezed out
                touch = [out[here & (u > hi - 0.0025)].mean(0), -out[here & (u < lo + 0.0025)].mean(0)]
                flat = min(t[0] / max(np.linalg.norm(t), 1e-6) for t in touch)
                turned = max(abs(np.arctan2(t[1], max(t[0], 1e-6))) for t in touch)
                x, y = mid * c - v0 * s, mid * s + v0 * c
                far = np.hypot(x - middle[0], y - middle[1])
                if flat < 0.88 or turned > 0.2:
                    continue
                found.append((10 * far + 6 * (1 - flat) + turned + 6 * max(0, 0.022 - (p[here, 2].max() - z)) * 10 + 4 * max(0, middle[2] - z - 0.02), x, y, z, a, hi - lo, 2 * wide))
    found.sort()
    kept = []
    for f in found:                                                    # different ones: another turn, or 1.5 cm away
        if f[0] < found[0][0] + 1.2 and all(np.hypot(f[1] - k[1], f[2] - k[2]) > 0.015 or abs((f[4] - k[4] + np.pi / 2) % np.pi - np.pi / 2) > 0.4 for k in kept):
            kept.append(f)
    return kept[:most]


def feet(v, r=0.0025):
    """Middles of small balls below the bottom. An uneven bottom touches a table at two points only and then trembles and sinks in."""
    low = v[:, 2].min()
    v = v[v[:, 2] < low + 0.0015]
    middle, found = (v[:, :2].min(0) + v[:, :2].max(0)) / 2, []
    for a in np.arange(8) * np.pi / 4:
        x = v[np.argmax(v[:, :2] @ [np.cos(a), np.sin(a)]), :2] - middle
        x = middle + x * max(0.0, 1 - r / max(np.linalg.norm(x), 1e-6))
        if all(np.linalg.norm(x - f) > 0.003 for f in found):
            found.append(x)
    return [np.array([*x, low + r - 0.0002]) for x in found]


def prepare(job):
    """Returns the line of the index for one model, or why it cannot be used."""
    word, name, src, out = job
    try:
        src = next(Path(src).glob("*/*.xml"))
        R = rest(src)
        if R is None:
            return word, name, "does not come to rest"
        m = mujoco.MjModel.from_xml_path(str(src))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        flat = np.concatenate([v for v, _ in corners(m, d)]) @ (R @ UPRIGHT).T
        size = []
        for a in np.arange(90) * np.pi / 180:                                     # turned so that it fills the smallest rectangle
            c, s = np.cos(a), np.sin(a)
            size.append(np.ptp(flat[:, 0] * c + flat[:, 1] * s) * np.ptp(flat[:, 1] * c - flat[:, 0] * s))
        a = -np.argmin(size) * np.pi / 180
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ R
        G, q = UPRIGHT.T @ R @ UPRIGHT, np.zeros(4)
        mujoco.mju_mat2Quat(q, G.ravel())
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        look, solid = next(src.parent.glob("*_visual.obj")), sorted(src.parent.glob("*_collider*.obj"))
        (out / f"{name}.obj").write_text(re.sub(r"(?m)^(mtllib|usemtl).*\n", "", look.read_text()))
        for i, f in enumerate(solid):
            (out / f"{name}_{i}.obj").write_text(re.sub(r"(?m)^(mtllib|usemtl).*\n", "", f.read_text()))
        picture = Image.open(next(src.parent.glob("*.png"))).convert("RGB")
        picture.thumbnail((512, 512))
        picture.save(out / f"{name}.png")
        q = " ".join(f"{x:.6f}" for x in q)
        meshes = "\n".join(f'    <mesh name="{name}_{i}" file="{name}_{i}.obj" scale="-1 1 1"/>' for i in range(len(solid)))
        shape = 'group="4" conaffinity="15" solref="0.025 1" solimp="0.998 0.998 0.001"'
        geoms = [f'      <geom name="{name}_{i}" type="mesh" mesh="{name}_{i}" {shape} density="500" quat="{q}"/>' for i in range(len(solid))]

        def build():
            (out / f"{name}.xml").write_text(XML.format(id=name, q=q, meshes=meshes, geoms="\n".join(geoms)))
            m = mujoco.MjModel.from_xml_path(str(out / f"{name}.xml"))
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            return m, d

        m, d = build()
        for i, x in enumerate(feet(np.concatenate([v for v, _ in corners(m, d)]) @ UPRIGHT.T)):
            x = " ".join(f"{c:.6f}" for c in UPRIGHT.T @ x)
            geoms.append(f'      <geom name="{name}_foot{i}" type="sphere" size="0.0025" pos="{x}" {shape} mass="1e-06"/>')
        m, d = build()
        turn = lambda ps: [(v @ UPRIGHT.T, f) for v, f in ps]
        solid, seen = turn(corners(m, d)), turn(corners(m, d, True))
        every = np.concatenate([v for v, _ in seen])
        lo, hi = every.min(0), every.max(0)
        body = np.concatenate([v for v, _ in solid])
        if np.abs(np.r_[body.min(0) - lo, body.max(0) - hi]).max() > 0.02 + 0.1 * (hi - lo).max():
            return word, name, "the physics does not fit the look"
        p, normal = points(solid)
        low = np.array([0, 0, body[:, 2].min()])
        middle = UPRIGHT @ d.xipos[1] - low
        big = min(1.0, LONG / (hi - lo)[:2].max(), HIGH / (hi - lo)[2])
        for less in (1, 0.94, 0.88, 0.82, 0.77, 0.72, 0.67, 0.62, 0.58, 0.54, 0.5, 0.46, 0.42):
            k = big * less
            ways = holds((p - low) * k, normal, middle * k)
            if ways:
                break
        else:
            return word, name, "nothing to hold"
        if ((hi - lo) * k)[:2].max() < 0.02:
            return word, name, "too small"
        return word, name, dict(lo=np.round(lo, 5).tolist(), hi=np.round(hi, 5).tolist(), scale=round(k, 3), low=round(float(low[2]), 5),
                                holds=[[round(x / k, 5) for x in w[1:4]] + [round(w[4], 4), round(w[5] / k, 5), round(w[6] / k, 5)] for w in ways])
    except Exception as e:                                                        # one broken file must not stop the rest
        return word, name, f"error {type(e).__name__}: {e}"[:200]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--raw", default="", help="folder with the unpacked downloads, <word>/<id>; missing ones are fetched")
    a.add_argument("--workers", type=int, default=3)
    a = a.parse_args()
    root = assets_dir() / "objects/library"
    raw = Path(a.raw).expanduser() if a.raw else root.with_name("library_raw")
    jobs = [(w, r, raw / w.replace(" ", "_") / r["id"]) for w, k in LIBRARY.items() for r in k["models"]]
    for w, r, to in jobs:
        to.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(lambda j: fetch(j[1], j[2]), jobs))
    print(len(jobs), "models of", len(LIBRARY), "kinds are here", flush=True)
    index, bad = {}, []
    todo = [(w, r["id"], str(to), str(root / w.replace(" ", "_") / r["id"])) for w, r, to in jobs]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, (word, name, row) in enumerate(pool.imap(prepare, todo, chunksize=4)):
            if isinstance(row, dict):
                index.setdefault(word, {})[name] = row
            else:
                bad.append((word, name, row))
            if i % 100 == 99:
                print(i + 1, "ready", flush=True)
    (root / "index.json").write_text(json.dumps(index))
    print(sum(map(len, index.values())), "models can be used,", len(bad), "not:", *bad, sep="\n  ")
