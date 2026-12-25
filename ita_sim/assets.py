"""Find rooms, objects and the robot on disk, and split them into train / val / test."""
import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np


def assets_dir() -> Path:
    p = os.environ.get("ITA_ASSETS_DIR") or os.environ.get("MLSPACES_ASSETS_DIR")
    if not p:
        raise FileNotFoundError("Set ITA_ASSETS_DIR to the folder made by scripts/v2_fetch_assets.py")
    return Path(p).expanduser()


def cache_dir() -> Path:
    p = Path(os.environ.get("ITA_CACHE_DIR", "~/.cache/ita_sim")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def robot_xml() -> Path:
    return assets_dir() / "robots/franka_droid/model.xml"


# ---------------------------------------------------------------- rooms
# Tried 8 times each without one valid scene: no free surface, or too small for the robot (mostly bathrooms).
NO_PLACE = {309, 404, 408, 409, 413, 418, 419, 420}
# The same is true for these new rooms. They stay in the lists, or every test seed would get another room.
TOO_SMALL = {421, 422, 424, 425}


def room_xml(room: int) -> Path:
    return assets_dir() / f"scenes/ithor/FloorPlan{room}_physics.xml"


def room_split(room: int) -> str:
    """AI2-THOR convention: in each group of 30 rooms, 1-20 train, 21-25 val, 26-30 test."""
    n = room % 100
    return "train" if n <= 20 else "val" if n <= 25 else "test"


def list_rooms(split: str | None = None) -> list[int]:
    found = []
    for p in (assets_dir() / "scenes/ithor").glob("FloorPlan*_physics.xml"):
        m = re.fullmatch(r"FloorPlan(\d+)_physics", p.stem)
        if m and p.exists():
            found.append(int(m[1]))
    return sorted(r for r in found if r not in NO_PLACE and (split is None or room_split(r) == split))


@lru_cache(maxsize=8)
def room_objects(room: int) -> dict:
    """Body name -> {category, is_static, ...} for everything in the room."""
    p = assets_dir() / f"scenes/ithor/FloorPlan{room}_physics_metadata.json"
    return json.loads(p.read_text())["objects"]


# ---------------------------------------------------------------- objects
@dataclass(frozen=True)
class Kind:
    """What we know about one type of object."""
    word: str                 # used in the command
    folder: str               # folder name in the library
    kg: float                 # normal weight (the library's own weights are not usable)
    grasp: str = "body"       # body: around the object, rim: on the edge, none: not picked up
    max_width: float = 0.0    # scale down so the narrow side is at most this (metres)
    holds: str = ""           # "on" or "in" when it can be a destination
    small: bool = False       # fits in a bowl
    grab: float = 0.035       # how far below its top the fingers hold it (metres)


KINDS = {k.word: k for k in [
    Kind("apple", "Apple", 0.18, max_width=0.066, small=True),
    Kind("tomato", "Tomato", 0.15, max_width=0.066, small=True),
    Kind("potato", "Potato", 0.20, max_width=0.066, small=True),
    Kind("egg", "Egg", 0.06, max_width=0.055, small=True),
    Kind("mug", "Mug", 0.30, grasp="rim", grab=0.025),
    Kind("cup", "Cup", 0.20, grasp="rim", grab=0.025),
    Kind("soap bottle", "SoapBottle", 0.35, max_width=0.07, grab=0.065),
    Kind("salt shaker", "SaltShaker", 0.15, max_width=0.07),
    Kind("pepper shaker", "Pepper_Shaker", 0.15, max_width=0.07),
    Kind("sponge", "DishSponge", 0.04, max_width=0.075),
    Kind("bowl", "Bowl", 0.25, grasp="rim", holds="in", grab=0.035),
    Kind("plate", "Plate", 0.45, grasp="none", holds="on"),
]}
# Same shape, only the powder inside is a little darker, and from above there is no difference at all.
SAME_LOOK = {"salt shaker": "pepper shaker", "pepper shaker": "salt shaker"}
# the rooms' own objects use other category names
ROOM_WORDS = {"Apple": "apple", "Tomato": "tomato", "Potato": "potato", "Egg": "egg", "Mug": "mug",
              "Cup": "cup", "SoapBottle": "soap bottle", "SaltShaker": "salt shaker",
              "PepperShaker": "pepper shaker", "DishSponge": "sponge", "Bowl": "bowl", "Plate": "plate"}
ROOM_KG = {"Lettuce": 0.5, "Bread": 0.5, "Pan": 1.2, "Pot": 1.5, "Kettle": 1.0, "Knife": 0.12,
           "ButterKnife": 0.06, "Fork": 0.05, "Spoon": 0.05, "Spatula": 0.08, "Ladle": 0.12,
           "Vase": 0.8, "Statue": 1.0, "Bottle": 0.6, "WineBottle": 1.2, "PaperTowelRoll": 0.25,
           "Book": 0.5, "CellPhone": 0.18, "Pen": 0.01, "Pencil": 0.01}


@dataclass(frozen=True)
class Item:
    """One object model, measured upright (z up) in its own frame, before scaling."""
    word: str
    name: str
    path: str                 # relative to the assets folder
    lo: tuple
    hi: tuple
    split: str
    scale: float              # makes it graspable (Kind.max_width)

    @property
    def size(self) -> np.ndarray:
        return (np.array(self.hi) - np.array(self.lo)) * self.scale

    @property
    def centre(self) -> np.ndarray:
        return (np.array(self.hi) + np.array(self.lo)) * self.scale / 2

    @property
    def graspable(self) -> bool:
        """Shallow bowls have such slanted walls that fingers pointing down slide off; they only hold things."""
        kind = KINDS[self.word]
        return kind.grasp == "body" or (kind.grasp == "rim" and self.size[2] > 0.4 * self.size[:2].min())

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.size[:2]) / 2) if self.size[:2].max() > 1.3 * self.size[:2].min() \
            else float(self.size[:2].max() / 2)


UPRIGHT = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])   # library files are y-up; this makes them z-up


def _measure(path: Path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and not m.geom_contype[g]:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            world = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            p = (world - d.xpos[1]) @ d.xmat[1].reshape(3, 3) @ UPRIGHT.T
            lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    return lo, hi


def build_index() -> list[Item]:
    items, root = [], assets_dir()
    for kind in KINDS.values():
        rows = []
        for p in sorted(root.glob(f"objects/thor/*/{kind.folder}/Prefab*/**/*.xml")):
            if not re.search(r"_\d+$", p.stem) or p.stem != p.parent.name:
                continue                                        # skip the _mesh / _prim / _old copies
            # The normal files use simple boxes for physics, up to 5 cm wider than what the camera sees.
            # The _mesh copies follow the visible shape within 0.5 cm.
            exact = p.with_name(p.stem + "_mesh.xml")
            p = exact if exact.exists() else p
            try:
                lo, hi = _measure(p)
            except ValueError:
                continue
            if not np.isfinite(lo).all() or (hi - lo).max() > 0.5:
                continue
            rows.append((p, lo, hi))
        rows.sort(key=lambda r: int(r[0].parent.name.rsplit("_", 1)[1]))
        n_test = max(1, round(len(rows) * 0.2)) if len(rows) >= 3 else 0
        for i, (p, lo, hi) in enumerate(rows):
            narrow = float((hi - lo)[:2].min())
            scale = min(1.0, kind.max_width / narrow) if kind.max_width else 1.0
            items.append(Item(kind.word, p.parent.name, p.relative_to(root).as_posix(), tuple(lo.round(5)),
                              tuple(hi.round(5)), "test" if i >= len(rows) - n_test else "train", round(scale, 3)))
    return items


@lru_cache(maxsize=1)
def _index() -> tuple:
    f = cache_dir() / "objects_v3.json"
    if not f.exists():
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps([asdict(i) for i in build_index()]))
        tmp.replace(f)
    return tuple(Item(**r) for r in json.loads(f.read_text()))


def items(word: str | None = None, split: str | None = None) -> list[Item]:
    """Object models. Types with fewer than 3 models are all 'train', so asking for test may be empty."""
    return [i for i in _index() if (word is None or i.word == word) and (split is None or i.split == split)]
