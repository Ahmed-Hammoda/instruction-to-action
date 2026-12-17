"""Step 34 round 2: LIBERO scenes with EXTRA objects, so that every place can be shown with many different objects.

LIBERO scenes are sparse (2-5 objects), so in round 1 only 12 new combinations could be generated. Here each scene's
BDDL file is copied and 3-4 extra graspable objects from LIBERO's own object set (groceries, bottles, boxes) are added
on free spots of the same table; fixtures, cameras, lighting and the original objects stay as they are.
The new scenes are only used to GENERATE training demos. The held-out test (scripts/24_compose_test_v2.py) runs in
the ORIGINAL scenes, and no generated demo ever uses a test (object type, place type) pair, in any scene.

    python scripts/25_augment_scenes.py --variants 2      # -> outputs/compose/scenes/*.bddl + scenes.json
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

# Objects the scripted robot handles well (scripts/21: >= 75 % in their own scenes), with their LIBERO type names.
POOL = ["cream_cheese", "butter", "chocolate_pudding", "alphabet_soup", "tomato_sauce", "bbq_sauce",
        "salad_dressing", "orange_juice", "ketchup", "milk", "cookies", "wine_bottle"]
SCENE_OF_SUITE = {"libero_goal": "GOAL_KITCHEN", "libero_spatial": "SPATIAL_KITCHEN", "libero_object": "OBJECT_FLOOR"}


def scene_bddls():
    """One BDDL per scene: the first task of each scene (as scripts/21_compose_candidates.py)."""
    from ita.eval.sim import LiberoSim
    s, out = LiberoSim(), {}
    for suite, n in [("libero_goal", 10), ("libero_spatial", 10), ("libero_object", 10), ("libero_10", 10),
                     ("libero_90", 90)]:
        for t in range(n):
            b = s._task(suite, t)[2]
            m = re.match(r"^([A-Z_]+SCENE\d+)_", os.path.basename(b))
            sc = m.group(1) if m else SCENE_OF_SUITE.get(suite)
            if sc and sc not in out:
                out[sc] = (suite, t, b)
    return out


def table_and_regions(text: str):
    """The table fixture name and the (x0, y0, x1, y1) ranges already used on it."""
    table = re.search(r"\(:fixtures\s+(\w+) - \w*(table|floor)\b", text)
    table = table.group(1) if table else "main_table"
    used = []
    for m in re.finditer(r"\(:target (\w+)\)\s*\(:ranges \(\s*\(([-\d.e ]+)\)", text):
        if m.group(1) == table:
            x0, y0, x1, y1 = map(float, m.group(2).split())
            used.append((x0, y0, x1, y1))
    return table, used


def free_spots(used, n, rng, margin=0.09):
    """n new 2 x 2 cm ranges on the table, >= margin from every used range and from each other, inside the area the
    existing objects occupy (so the robot can reach them)."""
    u = np.array(used)
    cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
    lo = np.array([max(cx.min() - 0.05, -0.30), max(cy.min() - 0.05, -0.30)])
    hi = np.array([min(cx.max() + 0.05, 0.20), min(cy.max() + 0.05, 0.30)])
    taken = [((a + c) / 2, (b + d) / 2) for a, b, c, d in used]
    spots = []
    for _ in range(4000):
        if len(spots) == n:
            break
        p = lo + rng.random(2) * (hi - lo)
        if all(np.hypot(p[0] - x, p[1] - y) >= margin for x, y in taken):
            taken.append(tuple(p))
            spots.append(p)
    return [(x - 0.01, y - 0.01, x + 0.01, y + 0.01) for x, y in spots]


def augment(text: str, table: str, extra: list[str], spots) -> str:
    regions = "".join(
        f"\n      (extra_{o}_region\n          (:target {table})\n          (:ranges (\n"
        f"              ({x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f})\n            )\n          )\n      )"
        for o, (x0, y0, x1, y1) in zip(extra, spots))
    text = re.sub(r"\(:regions", "(:regions" + regions, text, count=1)
    objs = "".join(f"\n    {o}_9 - {o}" for o in extra)               # instance suffix _9: never clashes
    text = re.sub(r"\(:objects", "(:objects" + objs, text, count=1)
    inits = "".join(f"\n    (On {o}_9 {table}_extra_{o}_region)" for o in extra)
    return re.sub(r"\(:init", "(:init" + inits, text, count=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", type=int, default=2, help="augmented copies per scene")
    ap.add_argument("--extra", type=int, default=4, help="extra objects per copy")
    ap.add_argument("--out", default="outputs/compose/scenes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first-variant", type=int, default=0, help="Step 35i: number the copies from here (aug2.. keeps "
                    "the names of earlier copies unique)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from ita.eval.sim import LiberoSim
    sim, made = LiberoSim(), []
    for scene, (suite, t, bddl) in sorted(scene_bddls().items()):
        text = open(bddl).read()
        table, used = table_and_regions(text)
        if not used:
            print(f"[aug] {scene}: no table regions found, skipped")
            continue
        block = re.search(r"\(:objects(.*?)\)", text, re.S).group(1)            # "butter_1 butter_2 - butter"
        present = set(re.findall(r"- (\w+)", block))
        pool = [o for o in POOL if o not in present]
        for v in range(args.first_variant, args.first_variant + args.variants):
            extra = list(rng.choice(pool, size=min(args.extra, len(pool)), replace=False))
            spots = free_spots(used, len(extra), rng)
            extra = extra[: len(spots)]
            path = out / f"{scene}_aug{v}.bddl"
            path.write_text(augment(text, table, extra, spots))
            try:                                             # does it load and settle?
                sim.load_bddl(str(path.resolve()))
                sim.env.reset()
                ok = True
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"[aug] {path.name}: does not load ({type(e).__name__}: {str(e)[:120]})")
            if ok:
                made.append({"scene": scene, "variant": v, "bddl": str(path.resolve()), "base_suite": suite,
                             "base_task": t, "extra": [f"{o}_9" for o in extra]})
                print(f"[aug] {path.name}: + {', '.join(extra)}")
    json.dump(made, open(out / "scenes.json", "w"), indent=1)
    print(f"[aug] {len(made)} augmented scenes -> {out / 'scenes.json'}")
