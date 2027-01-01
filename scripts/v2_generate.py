"""Make demonstrations with the scripted robot and keep only the clean ones.

    python scripts/v2_generate.py --out ~/ita_data/demos --demos 100 --workers 5
    python scripts/v2_generate.py --out ~/ita_data/demos --check --replay 10

Run the first line again to continue after a stop, or with a higher --demos to add more. It ends by itself when
the disk is nearly full. To end it early, press Ctrl+C or make a file called STOP in the output folder.
Only training rooms and training objects are used, except with --split val.
"""
import argparse
import collections
import json
import multiprocessing as mp
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_policy.held_out import HELD_OUT  # noqa: E402
from ita_sim import EnvConfig, HouseEnv, cases, skills  # noqa: E402
from ita_sim.arms import ARMS  # noqa: E402
from ita_sim.places import place_name  # noqa: E402
from ita_sim.record import check_demo, folder, make_demo, replay_demo  # noqa: E402

_env = None
# version 3: what a demo is about. In half of the normal and new ones the hand turns above the object, not on the way.
MIX = dict(normal=0.36, new=0.28, lesson=0.25, turn=0.11)
# The second part (--full): real cases, and single tasks with all kinds of objects, in houses and workplaces.
FULL = dict(case=0.40, many=0.50, lesson=0.06, turn=0.04)
# --skills: the general skills of skills.py, and the jobs that go wrong most often. In a good third of them something is done wrong on purpose and repaired.
SKILLS = dict(insert=0.24, peg=0.08, press=0.09, turn=0.08, stand=0.03, rack=0.11, battery=0.08, kit=0.08, button=0.05, fit=0.05, valve=0.05, stack=0.06)
MISTAKES = 0.75
# --beside: the same skills and jobs, but what has to go exactly into or onto something comes more often, and the hand mostly arrives beside the place.
# Training D was made with another mix: insert 0.27, peg 0.14, press 0.08, turn 0.06, rack 0.16, battery 0.11, kit 0.07, fit 0.05, button 0.02, stack 0.02, machine 0.01, test 0.01.
# Training E: insert 0.16, peg 0.08, press 0.10, stand 0.06, rack 0.13, battery 0.08, kit 0.09, fit 0.03, button 0.06, valve 0.07, feed 0.05, machine 0.03, test 0.06.
BESIDE = dict(insert=0.10, peg=0.04, press=0.06, stand=0.20, rack=0.12, battery=0.08, kit=0.09, fit=0.01, button=0.05, valve=0.05, turn=0.02, feed=0.05, machine=0.02, test=0.09, stack=0.02)
# --single: only single tasks with all kinds of objects, so that they are not forgotten while the jobs are trained.
SINGLE = dict(many=0.84, lesson=0.10, turn=0.06)
MORE = dict(so101=1.1)          # more tries than the other arms, because more of them fail; so all get about as many good demos


def recipe(seed, arms):
    """Version 3: arm and kind of demo of this seed. Seeds 2n and 2n + 1 belong together (lessons.py), so both get the same."""
    rng = np.random.default_rng([seed // 2, 9])
    kind = str(rng.choice(list(MIX), p=list(MIX.values())))
    about = dict(lesson={"lesson": True, "turn": "turn"}.get(kind, False), new=kind == "new",
                 above=bool(rng.random() < 0.5))
    return _arm(rng, arms), about


def recipe_full(seed, arms, mix=FULL):
    """The same for --full, and where it happens and if all kinds of objects are used."""
    rng = np.random.default_rng([seed // 2, 13])
    kind, where = str(rng.choice(list(mix), p=list(mix.values()))), str(rng.choice(["houses", "places"], p=[0.45, 0.55]))
    about = dict(case=kind == "case", lesson={"lesson": True, "turn": "turn"}.get(kind, False), above=bool(rng.random() < 0.5), tries=4 if kind == "case" else 2)
    return _arm(rng, arms), about, "places" if kind == "case" else where, kind in ("case", "many")


def recipe_skills(seed, arms, mix=SKILLS):
    """The arm and the skill or job of --skills or --beside."""
    rng = np.random.default_rng([seed, 17])
    arm = _arm(rng, arms)
    mine = [n for n in mix if n in cases.can(arm) + skills.can(arm)]
    share = np.array([mix[n] for n in mine])
    return arm, str(rng.choice(mine, p=share / share.sum()))


def _arm(rng, arms):
    share = np.array([MORE.get(a, 1.0) for a in arms])
    return str(rng.choice(arms, p=share / share.sum()))


def work(seed, root, push, miss, split, late, lessons=False, arms=(), where="houses", full=False, skill=False, beside=False, single=False):
    global _env
    if _env is None:
        _env = HouseEnv(EnvConfig(split=split, wide=bool(arms), stand=bool(arms), where=where))
    t = time.time()
    try:
        if skill or beside:
            arm, name = recipe_skills(seed, arms, BESIDE if beside else SKILLS)
            _env.cfg.many = _env.cfg.even = True
            _env.use(arm)
            _env.go("places")
            row = make_demo(_env, seed, root, push, case=name, tries=4, mistakes=0.3 if beside else MISTAKES, beside=0.75 if beside else 0.0)
        elif full or single:
            arm, about, where, _env.cfg.many = recipe_full(seed, arms, SINGLE if single else FULL)
            _env.use(arm)
            _env.go(where)
            row = make_demo(_env, seed, root, push, miss, late, without=HELD_OUT, **about)
        elif arms:
            arm, about = recipe(seed, arms)
            _env.use(arm)
            row = make_demo(_env, seed, root, push, miss, late, without=HELD_OUT, **about)
        else:
            row = make_demo(_env, seed, root, push, miss, late, lessons, HELD_OUT if lessons else ())
    except Exception as e:                       # one bad seed must not end a run of days
        row = dict(seed=seed, saved=False, why=f"error {type(e).__name__}: {e}"[:200])
    return dict(row, sec=round(time.time() - t, 1))


def read_list(root):
    f = root / "seeds.jsonl"
    rows = {}
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:             # half a line after a power cut
            continue
        rows[r["seed"]] = r
    return rows


def report(rows):
    good = [r for r in rows if r["saved"]]
    print(f"\nsaved {len(good)} of {len(rows)} seeds ({100 * len(good) / max(1, len(rows)):.0f}%)")
    if not good:
        return
    print(f"size {sum(r['kb'] for r in good) / 1024:.0f} MB, {sum(r['kb'] for r in good) / len(good):.0f} KB each, "
          f"{sum(r['steps'] for r in good) / len(good):.0f} steps each, "
          f"{sum(r['pushes'] > 0 for r in good)} with a push, {sum(r.get('miss', False) for r in good)} with a second try, "
          f"{sum(bool(r.get('late')) for r in good)} with a late one")
    for k, f in (("case", lambda r: r.get("case") or "none"), ("way", lambda r: r.get("way", 0)), ("slips", lambda r: r.get("slips", 0)), ("ways back", lambda r: len(r.get("fixes", []))), ("repaired", lambda r: "+".join(r.get("repaired", [])) or "nothing"), ("arm", lambda r: r.get("arm", "franka")), ("new object", lambda r: r.get("new", False)), ("lesson", lambda r: r.get("lesson", "none")), ("task", lambda r: r["relation"] or "pick"), ("object", lambda r: r["target"].rsplit("_", 1)[0]),
                 ("place", lambda r: place_name(r["room"])), ("base", lambda r: r.get("base") or "thin pillar"), ("room", lambda r: r["room"])):
        c = collections.Counter(f(r) for r in good)
        print(f"{k}:", ", ".join(f"{a} {b}" for a, b in sorted(c.items(), key=lambda x: -x[1])))
    bad = collections.Counter(r["why"][:30] for r in rows if not r["saved"])
    print("not saved:", dict(bad.most_common(8)))


def generate(a, root):
    for left in root.glob("[0-9]*/[0-9]*.tmp"):  # unfinished demos of a run that was killed
        shutil.rmtree(left)
    rows = read_list(root)
    start = saved = sum(r["saved"] for r in rows.values())
    seed, t0 = a.first_seed, time.time()
    f = open(root / "seeds.jsonl", "a", encoding="utf8")
    f.write("\n" if rows else "")
    stop = crashes = 0
    pool, running = None, {}
    print(f"{saved} demos present, goal {a.demos}", flush=True)
    try:
        while True:
            if (root / "STOP").exists():
                stop = stop or "STOP file found"
            if shutil.disk_usage(root).free < a.keep_free * 2**30:
                stop = stop or f"less than {a.keep_free} GB free on this disk"
            if pool is None:
                pool = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=50)
            while not stop and saved + len(running) < a.demos and len(running) < 2 * a.workers:
                if seed not in rows:
                    running[pool.submit(work, seed, str(root), a.push, a.miss, a.split, a.late, a.lessons, a.arms, a.where, a.full, a.skills, a.beside, a.single)] = seed
                seed += 1
            if not running:
                break
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                s = running.pop(job)
                try:
                    r = job.result()
                except BrokenProcessPool:        # a worker died; its neighbours are lost too, so do them again
                    crashes += 1
                    print(f"a worker died near seed {s}, starting again ({crashes})", flush=True)
                    if crashes > 20:
                        raise
                    pool.shutdown(cancel_futures=True)
                    pool, seed, running = None, min([s, *running.values()]), {}
                    if crashes % 3 == 0:         # the same seed may be the reason
                        rows[seed] = dict(seed=seed, saved=False, why="worker died")
                        f.write(json.dumps(rows[seed]) + "\n")
                    break
                rows[s] = r
                saved += r["saved"]
                f.write(json.dumps(r) + "\n")
                f.flush()
                if len(rows) % a.every == 0:
                    rate = (saved - start) / (time.time() - t0) * 3600
                    left = (a.demos - saved) / max(rate, 1e-9)
                    print(f"{time.strftime('%H:%M')} saved {saved}/{a.demos}, {rate:.0f} per hour, "
                          f"{left:.1f} h left", flush=True)
    except KeyboardInterrupt:
        stop = "stopped by hand"
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
        f.close()
    if stop:
        print("ended early:", stop)
    print(f"{saved - start} new demos in {(time.time() - t0) / 60:.1f} min")
    report(list(rows.values()))


def check(a, root):
    good = [r for r in read_list(root).values() if r["saved"]]
    with mp.get_context("spawn").Pool(a.workers) as p:
        found = p.map(check_demo, [folder(root, r["seed"]) for r in good], chunksize=8)
    bad = [(r["seed"], w) for r, w in zip(good, found) if w]
    print(f"checked {len(good)} demos, {len(bad)} with a problem", bad[:10])
    on_disk = {int(p.name) for p in root.glob("[0-9]*/*") if p.name.isdigit()}
    print("folders without a line in the list:", len(on_disk - {r["seed"] for r in good}))
    if a.replay and good:
        env = HouseEnv(EnvConfig(split=a.split, images=False))
        step = max(1, len(good) // a.replay)
        res = [(r["seed"], *replay_demo(env, folder(root, r["seed"]))) for r in good[::step][:a.replay]]
        print(f"replayed {len(res)}, success {sum(ok for _, ok, _ in res)}, "
              f"largest difference in hand position {1000 * max(x for *_, x in res):.3f} mm")
        print("replay failed for", [s for s, ok, _ in res if not ok])
    report(list(read_list(root).values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--demos", type=int, default=100, help="how many clean demos the folder should hold in the end")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=100_000, help="seeds below this are for tests")
    p.add_argument("--push", type=float, default=0.4, help="share of demos in which the hand is pushed off its path")
    p.add_argument("--miss", type=float, default=0.33, help="share of tries in which it first misses the object on purpose")
    p.add_argument("--late", type=float, default=0, help="share of tries that notice a mistake only later: empty hand or lost object")
    p.add_argument("--lessons", nargs="?", const=True, default=False, choices=("turn",),
                   help="only scenes of ita_sim/lessons.py, without the combinations kept for tests; with 'turn' only that lesson")
    p.add_argument("--arms", nargs="?", const=",".join(ARMS), default="", type=lambda s: tuple(x for x in s.split(",") if x),
                   help="version 3: these arms in turn (all when no name is given), with the mix of recipe()")
    p.add_argument("--full", action="store_true", help="with --arms: the mix of recipe_full(), with real cases and all kinds of objects")
    p.add_argument("--skills", action="store_true", help="with --arms: the mix of recipe_skills(), general skills and hard jobs with repaired mistakes")
    p.add_argument("--beside", action="store_true", help="with --arms: the mix BESIDE; the hand mostly arrives beside the hole, button or lever and goes sideways before it goes down")
    p.add_argument("--single", action="store_true", help="with --arms: like --full, but only single tasks")
    p.add_argument("--where", default="houses", choices=("houses", "places", "all"), help="houses, workplaces (ita_sim/places.py) or all of them")
    p.add_argument("--split", default="train", choices=("train", "val"),
                   help="val: rooms and objects that are never trained, only to check a training")
    p.add_argument("--keep-free", type=float, default=5, help="end when the disk has fewer GB free than this")
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--check", action="store_true", help="test the saved demos instead of making new ones")
    p.add_argument("--replay", type=int, default=0, help="with --check: play this many again in the simulator")
    a = p.parse_args()
    root = Path(a.out).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    (check if a.check else generate)(a, root)
