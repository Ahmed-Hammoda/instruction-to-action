"""Download the robot, the objects and a list of rooms (made by Ai2 for MolmoSpaces, CC BY 4.0).

Needs the molmo-spaces package (https://github.com/allenai/molmospaces) for the download only;
ita_sim itself does not import it. About 5 GB for 18 rooms, most of it the object library.

    export MLSPACES_CACHE_DIR=~/ita_data/cache MLSPACES_ASSETS_DIR=~/ita_data/assets
    python scripts/v2_fetch_assets.py --rooms 1-10,201-204,301-304
    export ITA_ASSETS_DIR=$MLSPACES_ASSETS_DIR
"""
import argparse
import os
import re

p = argparse.ArgumentParser()
p.add_argument("--rooms", default="1-10,201-204,301-304", help="iTHOR room numbers, e.g. 1-10,201")
a = p.parse_args()
for v in ("MLSPACES_CACHE_DIR", "MLSPACES_ASSETS_DIR"):
    if not os.environ.get(v):
        p.error(f"set {v} first")

from molmo_spaces import molmo_spaces_constants as c  # noqa: E402

# Ask only for what we use. The complete set, with its ready-made grasps, is far larger.
KEEP = dict(robots=["franka_droid"], scenes=["ithor", "refs"], objects=["thor", "objathor_metadata"], grasps=[])
have = c.DATA_TYPE_TO_SOURCE_TO_VERSION
wanted = {k: {s: v for s, v in have[k].items() if s in KEEP[k] or (k == "robots" and s == "franka_fr3")} for k in KEEP}
have.clear()
have.update(wanted)

from molmo_spaces.utils.lazy_loading_utils import install_scene_from_path  # noqa: E402

rooms = set()
for part in a.rooms.split(","):
    first, _, last = part.partition("-")
    rooms.update(range(int(first), int(last or first) + 1))

c.get_resource_manager()
found = {}
for paths in c.get_scenes("ithor", "train").values():
    for path in (paths.values() if isinstance(paths, dict) else paths):
        for q in (path.values() if isinstance(path, dict) else [path]):
            m = re.search(r"FloorPlan(\d+)_physics\.xml$", str(q))
            if m:
                found[int(m[1])] = q
for r in sorted(rooms):
    if r not in found:
        print(f"room {r}: does not exist", flush=True)
        continue
    install_scene_from_path(found[r])
    print(f"room {r}: ready", flush=True)
