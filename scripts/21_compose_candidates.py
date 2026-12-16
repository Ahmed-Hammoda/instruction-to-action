"""Step 34a: every NEW object -> place combination in every LIBERO scene, and whether the scripted robot can do it.

For each scene (23: the LIBERO-90 kitchens / living rooms / studies + the Goal, Spatial and Object scenes) the scene of
its first task is loaded, and every (movable object, receptacle) pair whose (object type, place type) is NOT the goal of
any LIBERO task becomes a candidate ("put the ketchup on the plate" where the ketchup only ever went into the basket).
The scripted robot (ita/data/scripted.py) tries each candidate from several start states; the success rate says if the
combination is physically doable. Output: outputs/compose/candidates.json (used to choose the held-out TEST
combinations and the combinations to generate demos for, scripts/22_generate_demos.py).

    python scripts/21_compose_candidates.py --workers 20 --tries 4
"""

import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
SUITES = [("libero_goal", 10), ("libero_spatial", 10), ("libero_object", 10), ("libero_10", 10), ("libero_90", 90)]
SCENE_OF_SUITE = {"libero_goal": "GOAL_KITCHEN", "libero_spatial": "SPATIAL_KITCHEN", "libero_object": "OBJECT_FLOOR"}

# Receptacles a thing can be put on / in, with the BDDL predicate and the words used in LIBERO instructions.
# key: regex on the target name (object or region site) -> (predicate, phrase)
TARGETS = [
    (r"^plate_\d+$", "on", "on the plate"),
    (r"^akita_black_bowl_\d+$", "on", "in the black bowl"),
    (r"^white_bowl_\d+$", "on", "in the white bowl"),
    (r"^basket_\d+_contain_region$", "in", "in the basket"),
    (r"^wooden_tray_\d+_contain_region$", "in", "in the tray"),
    (r"^flat_stove_\d+_cook_region$", "on", "on the stove"),
    (r"^wooden_cabinet_\d+_top_side$", "on", "on top of the cabinet"),
    (r"^white_cabinet_\d+_top_side$", "on", "on top of the cabinet"),
    (r"^wine_rack_\d+_top_region$", "on", "on the wine rack"),
    (r"^wooden_two_layer_shelf_\d+_top_side$", "on", "on top of the shelf"),
    (r"^desk_caddy_\d+_(front|back|left|right)_contain_region$", "in", None),   # phrase from the compartment
    (r"^.*_plate_left_region$", "on", "to the left of the plate"),             # Step 35c: next to the plate
    (r"^.*_plate_right_region$", "on", "to the right of the plate"),
]
# Things the robot can pick up (type -> words). Plates, baskets, trays, caddies are receptacles only.
OBJECTS = {
    "akita_black_bowl": "black bowl", "white_bowl": "white bowl", "cream_cheese": "cream cheese", "butter": "butter",
    "chocolate_pudding": "chocolate pudding", "wine_bottle": "wine bottle", "ketchup": "ketchup",
    "alphabet_soup": "alphabet soup", "tomato_sauce": "tomato sauce", "milk": "milk", "orange_juice": "orange juice",
    "bbq_sauce": "bbq sauce", "salad_dressing": "salad dressing", "new_salad_dressing": "salad dressing",
    "porcelain_mug": "white mug", "red_coffee_mug": "red mug", "white_yellow_mug": "yellow and white mug",
    "moka_pot": "moka pot", "black_book": "black book", "yellow_book": "yellow book", "cookies": "cookie box",
    "glazed_rim_porcelain_ramekin": "ramekin",
}


TARGET_FILTER = os.environ.get("ITA_TARGETS")      # Step 35c: only targets matching this regex (e.g. plate|bowl)


def typ(name: str) -> str:
    return re.sub(r"_\d+", "", name)


def target_info(name: str):
    for pat, pred, phrase in TARGETS:
        if re.match(pat, name):
            if phrase is None:
                part = re.match(r".*_(front|back|left|right)_contain_region$", name).group(1)
                phrase = f"in the {part} compartment of the caddy"
            return pred, phrase
    return None


def scene_name(suite: str, bddl: str) -> str:
    m = re.match(r"^([A-Z_]+SCENE\d+)_", os.path.basename(bddl))
    return m.group(1) if m else SCENE_OF_SUITE.get(suite, suite)


def trained_pairs_and_scenes():
    from ita.eval.sim import LiberoSim
    s = LiberoSim()
    trained, scenes = set(), {}
    for suite, n in SUITES:
        for t in range(n):
            _, task, bddl = s._task(suite, t)
            p = s._parse(bddl)
            sc = scene_name(suite, bddl)
            scenes.setdefault(sc, (suite, t))
            for g in p["goal_state"]:
                if g[0].lower() in ("on", "in"):
                    trained.add((typ(g[1]), typ(g[2])))
    return trained, scenes


def settle(s) -> None:
    """Random placement (LIBERO's sampler) + the usual no-op settle steps."""
    from ita.eval.rollout import NOOP, SETTLE_STEPS
    s._cameras(False)
    s.env.reset()
    for _ in range(SETTLE_STEPS):
        s.obs, _, _, _ = s.env.step(NOOP.tolist())


def candidates(job):
    """Load a scene, list its new combinations (no simulation yet)."""
    from ita.eval.sim import LiberoSim
    scene, (suite, t), trained = job[:3]
    bddl = job[3] if len(job) > 3 else None
    s = LiberoSim()
    if bddl:                                               # round 2: a scene with extra objects
        s.load_bddl(bddl)
        settle(s)
    else:
        s.load(suite, t)
        s.reset(0)
    E = s.env.env
    names = list(E.objects_dict) + list(E.object_sites_dict)
    objs = [o for o in E.objects_dict if typ(o) in OBJECTS]
    tgts = [(n, *target_info(n)) for n in names if target_info(n)]
    # Only unambiguous references: skip object / target types that occur more than once in the scene.
    count = {}
    for n in objs + [n for n, *_ in tgts]:
        count[typ(n)] = count.get(typ(n), 0) + 1
    out = []
    for o in objs:
        for tname, pred, phrase in tgts:
            if count[typ(o)] > 1 or count[typ(tname)] > 1 or typ(o) == typ(tname) or tname.startswith(o):
                continue
            if (typ(o), typ(tname)) in trained:
                continue
            if TARGET_FILTER and not re.search(TARGET_FILTER, tname):
                continue
            out.append({"scene": scene, "suite": suite, "task": t, "object": o, "target": tname, "pred": pred,
                        "text": f"put the {OBJECTS[typ(o)]} {phrase}", **({"bddl": bddl} if bddl else {})})
    s.close()
    return out


def attempt(c_tries):
    from ita.eval.sim import LiberoSim
    from ita.data.scripted import ScriptedPickPlace
    c, tries = c_tries
    s = LiberoSim()
    if c.get("bddl"):
        s.load_bddl(c["bddl"])
    else:
        s.load(c["suite"], c["task"])
    res = []
    for i in range(tries):
        if c.get("bddl"):
            settle(s)
        else:
            s.reset(40 + i)
        goal = [[c["pred"], c["object"], c["target"]]]
        s.set_custom_goal(goal)
        if s.success():                                    # already true at the start: not a real task
            res.append(-1)
            continue
        try:
            res.append(int(ScriptedPickPlace(s, record=False, rng=np.random.default_rng(i)).run(c["object"], c["target"])["success"]))
        except Exception:  # noqa: BLE001
            res.append(-2)
    s.close()
    return {**c, "tries": res, "rate": sum(r == 1 for r in res) / tries}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--out", default="outputs/compose/candidates.json")
    ap.add_argument("--scenes", default=None, help="round 2: scenes.json of scripts/25_augment_scenes.py (scan "
                    "those scenes instead of the LIBERO ones)")
    args = ap.parse_args()
    trained, scenes = trained_pairs_and_scenes()
    print(f"{len(scenes)} scenes, {len(trained)} trained (object type, place type) pairs", flush=True)
    with Pool(args.workers) as p:
        if args.scenes:
            jobs = [(f"{d['scene']}_aug{d['variant']}", (d["base_suite"], d["base_task"]), trained, d["bddl"])
                    for d in json.load(open(args.scenes))]
        else:
            jobs = [(sc, st, trained) for sc, st in scenes.items()]
        cands = [c for lst in p.map(candidates, jobs) for c in lst]
        print(f"{len(cands)} new combinations to try", flush=True)
        rows = p.map(attempt, [(c, args.tries) for c in cands], chunksize=1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"trained_pairs": sorted(map(list, trained)), "candidates": rows}, open(args.out, "w"), indent=1)
    for r in sorted(rows, key=lambda r: (r["scene"], -r["rate"])):
        print(f"{r['rate']:.2f} {str(r['tries']):16s} {r['scene']:20s} {r['text']}", flush=True)
    ok = [r for r in rows if r["rate"] >= 0.5]
    print(f"\n{len(ok)} of {len(rows)} new combinations doable by the scripted robot (>= 50 %), in "
          f"{len({r['scene'] for r in ok})} scenes")
