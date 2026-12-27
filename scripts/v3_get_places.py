"""Download the free models and surface pictures for the workplaces (ita_sim/places.py) and convert them for MuJoCo.

    pip install trimesh pillow
    python scripts/v3_get_places.py            # 120 MB to download, 146 MB in $ITA_ASSETS_DIR/places

Everything is from Poly Haven (https://polyhaven.com), licence CC0. The list with addresses and check sums is
ita_sim/places_files.json. Run it again after a stop: files that are complete are not downloaded again.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_sim import assets  # noqa: E402

LIST = Path(assets.__file__).with_name("places_files.json")
SIZE = (512, 512)                        # of all pictures


def download(raw: Path):
    def one(f):
        name, url, _, md5 = f
        p = raw / name
        assert ".." not in name and url.startswith("https://dl.polyhaven.org/"), f
        if not (p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == md5):
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-list/1.0"}), timeout=60).read()
            if hashlib.md5(data).hexdigest() != md5:
                return name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    files = [f for _, _, x in json.loads(LIST.read_text()) for f in x]
    print(f"{len(files)} files, {sum(f[2] for f in files) / 1e6:.0f} MB")
    with cf.ThreadPoolExecutor(8) as pool:
        wrong = [x for x in pool.map(one, files) if x]
    if wrong:
        sys.exit(f"these files are not as expected, try again later: {wrong}")


def convert_model(file: Path, out: Path) -> dict:
    """One OBJ and one picture per material, in metres, standing on z = 0 with the middle at the origin."""
    import trimesh
    from PIL import Image
    scene, parts = trimesh.load(file, process=False), {}
    turn = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    for node in scene.graph.nodes_geometry:
        place, name = scene.graph[node]
        m = scene.geometry[name].copy()
        m.apply_transform(turn @ place)
        parts.setdefault(m.visual.material.name or name, []).append(m)
    points = np.concatenate([m.vertices for ms in parts.values() for m in ms])
    low, high = points.min(0), points.max(0)
    shift = -np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    out.mkdir(parents=True, exist_ok=True)
    row = dict(size=(high - low).round(4).tolist(), parts=[], faces=0)
    for i, ms in enumerate(parts.values()):
        first = np.cumsum([0] + [len(m.vertices) for m in ms])
        v = np.concatenate([m.vertices + shift for m in ms])
        uv = np.concatenate([m.visual.uv if m.visual.uv is not None else np.zeros((len(m.vertices), 2)) for m in ms])
        faces = np.concatenate([m.faces + n for m, n in zip(ms, first)])
        a, b, c = (v[faces[:, k]] for k in range(3))
        faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
        if len(faces) < 4:
            continue
        with open(out / f"{i}.obj", "w") as o:
            o.writelines(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in v)
            o.writelines(f"vt {x:.5f} {y:.5f}\n" for x, y in uv)
            o.writelines(f"f {x}/{x} {y}/{y} {z}/{z}\n" for x, y, z in faces + 1)
        look = ms[0].visual.material
        picture, colour = getattr(look, "baseColorTexture", None), getattr(look, "baseColorFactor", None)
        colour = np.ones(4) if colour is None else np.array(colour, float) / (255 if np.max(colour) > 1 else 1)
        part = dict(mesh=f"{i}.obj", faces=len(faces), rgba=colour.round(3).tolist())
        if picture is not None:
            picture.convert("RGB").resize(SIZE, Image.LANCZOS).save(out / f"{i}.png")
            part["picture"] = f"{i}.png"
        row["parts"].append(part)
        row["faces"] += len(faces)
    return row


def convert(raw: Path, out: Path):
    from PIL import Image
    (out / "surfaces").mkdir(parents=True, exist_ok=True)
    for f in sorted((raw / "textures").glob("*.jpg")):
        Image.open(f).convert("RGB").resize(SIZE, Image.LANCZOS).save(out / "surfaces" / f"{f.stem}.png")
    info = {f.stem: convert_model(f, out / "models" / f.stem) for f in sorted((raw / "models").glob("*/*.gltf"))}
    (out / "models.json").write_text(json.dumps(info))
    print(f"{len(info)} models and {len(list((out / 'surfaces').glob('*.png')))} surfaces in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="", help="folder for the downloaded files (default: places_raw next to the converted ones)")
    p.add_argument("--out", default="", help="default: $ITA_ASSETS_DIR/places")
    a = p.parse_args()
    raw, out = Path(a.raw or assets.assets_dir() / "places_raw").expanduser(), Path(a.out or assets.assets_dir() / "places").expanduser()
    download(raw)
    convert(raw, out)
