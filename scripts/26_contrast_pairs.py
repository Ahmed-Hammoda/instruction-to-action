"""Step 35: CONTRAST PAIRS - the same start, the same object, different places; only the sentence differs.

Why: after Step 34 the robot still links "this object in this room" to one place and reads the place words weakly
(interference: teaching "cream cheese -> plate" broke "cream cheese -> bowl"). Here every kept start position gives
2-4 demos that begin from the IDENTICAL simulator state and move the SAME object to DIFFERENT places, so the only way
to tell them apart is the sentence.

Groups = (scene, object) with >= 2 places the scripted robot can do:
  - the object's NEW places (candidates of scripts/21 with rate >= 50 %, round-1 scenes + scenes with extra objects),
    with the same filters as the plan (never a held-out test combination, test (object type, place type) pair or
    test sentence, never a new sentence that is word for word a LIBERO task), and
  - the object's ORIGINAL places: the LIBERO tasks of that scene whose goal is one "on / in" with this object
    (their own LIBERO sentence and bank row: a trained task, now also from the same start as the new places).
All sentences must already be in lang_bank_gen.npz (no new bank: the bank and its rows stay those of Step 34).

For each group: random start (env.reset + settle), save the simulator state, then for each place: restore the state,
run the scripted robot. A start is kept when >= 2 places succeed. Episodes: ep26000 + 50*group + 4*start + place.

    python scripts/26_contrast_pairs.py --plan-only                # -> outputs/compose/plan_contrast.json
    python scripts/26_contrast_pairs.py --starts 12 --workers 8   # generate (resumable), rebuild generated.json
"""

import argparse
import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")
EP_BASE, PER_GROUP, MAX_T = 26000, 50, 4


def typ(n: str) -> str:
    return re.sub(r"_\d+", "", n)


def build_plan(args):
    from ita.data.embed import sim_task_names
    from ita.eval.sim import LiberoSim
    from ita.utils import load_config
    import importlib.util
    spec = importlib.util.spec_from_file_location("p23", Path(__file__).parent / "23_compose_plan.py")
    p23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p23)
    spec = importlib.util.spec_from_file_location("p21", Path(__file__).parent / "21_compose_candidates.py")
    p21 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p21)
    TEST = p23.TEST
    cache = Path(os.path.expanduser(load_config()["data"]["cache_dir"]))
    z = np.load(cache / "lang_bank_gen.npz", allow_pickle=True)
    row_of = {str(t): r for r, t in enumerate(z["text"][:, 0])}
    known = {n.lower() for s in ("libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90")
             for n in sim_task_names(s)}
    c1 = json.load(open(args.candidates))["candidates"]
    c2 = json.load(open(args.candidates_aug))["candidates"]
    test_texts = {t for _, t in TEST}
    test_key = set(TEST)
    test_pairs = {(typ(c["object"]), typ(c["target"])) for c in c1 if (c["scene"], c["text"]) in test_key}
    assert len(test_pairs) == len(TEST), "test combinations not found among the round-1 candidates"
    if args.extra:                         # Step 35c: candidates of other targets (plate sides, bowls), these only
        c1, c2 = [], [c for f in args.extra for c in json.load(open(f))["candidates"]]
        if args.known_ok:
            known = set()
        missing = sorted({c["text"] for c in c2 if c["rate"] >= args.min_rate and c["text"] not in test_texts
                          and (typ(c["object"]), typ(c["target"])) not in test_pairs and c["text"] not in row_of})
        if missing:                        # new sentences: append rows (old rows unchanged), swap the file atomically
            from ita.data.language import build_skill_bank
            cfg = load_config()
            texts = []
            for t in missing:
                for u in [t] + p23.plan(t):
                    if u not in row_of and u not in texts:
                        texts.append(u)
            tmp = build_skill_bank(cfg["data"]["cache_dir"], cfg["encoders"]["text"], texts, seed=3,
                                   name="lang_bank_gen_v5tmp.npz", base="lang_bank_gen.npz",
                                   exclude=test_texts | {u for t in test_texts for u in p23.plan(t)})
            import shutil
            shutil.copy(cache / "lang_bank_gen.npz", cache / "lang_bank_gen_r3.npz")
            os.replace(tmp, cache / "lang_bank_gen.npz")
            z = np.load(cache / "lang_bank_gen.npz", allow_pickle=True)
            row_of = {str(t): r for r, t in enumerate(z["text"][:, 0])}
            print(f"[plan] bank: + {len(texts)} sentences -> {len(row_of)} rows (old rows unchanged, backup lang_bank_gen_r3.npz)")

    # original LIBERO goals per scene: scene -> [(object, target, pred, sentence)]
    s = LiberoSim()
    orig = {}
    for suite, n in p21.SUITES:
        for t in range(n):
            _, task, bddl = s._task(suite, t)
            p = s._parse(bddl)
            g = [x for x in p["goal_state"]]
            if len(g) != 1 or g[0][0].lower() not in ("on", "in"):
                continue
            text = task.language.lower().strip()
            if text not in row_of:
                continue
            orig.setdefault(p21.scene_name(suite, bddl), []).append((g[0][1], g[0][2], g[0][0].lower(), text))

    groups = {}
    for c in c1 + c2:
        if c["rate"] < args.min_rate or c["text"] in test_texts or c["text"] in known \
                or (typ(c["object"]), typ(c["target"])) in test_pairs or c["text"] not in row_of:
            continue
        k = (c["scene"], c["object"])
        g = groups.setdefault(k, {"scene": c["scene"], "suite": c["suite"], "task": c["task"], "object": c["object"],
                                  **({"bddl": c["bddl"]} if c.get("bddl") else {}), "targets": []})
        g["targets"].append({"target": c["target"], "pred": c["pred"], "text": c["text"], "row": row_of[c["text"]],
                             "kind": "new"})
    for g in groups.values():
        base = re.sub(r"_aug\d+$", "", g["scene"])
        have = {t["target"] for t in g["targets"]}
        for o, tgt, pred, text in orig.get(base, []):
            if o == g["object"] and tgt not in have and text not in test_texts:
                g["targets"].append({"target": tgt, "pred": pred, "text": text, "row": row_of[text], "kind": "orig"})
                have.add(tgt)
    out = [g for g in groups.values() if len(g["targets"]) >= 2]
    for g in out:                              # original places first (they are the ones being forgotten), max 4
        g["targets"] = sorted(g["targets"], key=lambda t: t["kind"] != "orig")[:MAX_T]
    out = sorted(out, key=lambda g: (-sum(t["kind"] == "orig" for t in g["targets"]), g["scene"]))[:args.max_groups]
    for i, g in enumerate(out):
        g["gid"] = i
    n_orig = sum(t["kind"] == "orig" for g in out for t in g["targets"])
    print(f"[plan] {len(out)} groups (scene, object) with >= 2 places; {sum(len(g['targets']) for g in out)} places "
          f"({n_orig} original LIBERO places)")
    for g in out:
        print(f"  {g['scene']:22s} {g['object']:22s} " + " | ".join(f"{t['kind'][0]}:{t['text']}" for t in g["targets"]))
    json.dump({"groups": out}, open(args.plan, "w"), indent=1)
    print(f"[plan] -> {args.plan}")


def worker(a):
    wid, jobs, cache, seed, n_starts, n_views, EP_BASE_ARG = a
    import torch
    from ita.data.embed import DinoEncoder, encode_episode
    from ita.data.scripted import ScriptedPickPlace
    from ita.eval.rollout import NOOP, SETTLE_STEPS
    from ita.eval.sim import LiberoSim
    from ita.utils import load_config
    cfg = load_config()
    enc = DinoEncoder(cfg["encoders"]["vision"], "cuda")
    size = cfg["encoders"]["image_size"]
    sim = LiberoSim()
    have = {int(f.stem[2:]) for f in (cache / "episodes").glob("ep2[6-9][0-9][0-9][0-9].npz")}
    for g in jobs:
        try:
            if g.get("bddl"):
                sim.load_bddl(g["bddl"])
            else:
                sim.load(g["suite"], g["task"])
        except Exception as e:  # noqa: BLE001
            print(f"[w{wid}] {g['scene']}: load failed {e}", flush=True)
            continue
        names = set(sim.env.env.object_states_dict)
        tg = [(j, t) for j, t in enumerate(g["targets"]) if g["object"] in names and t["target"] in names]
        if len(tg) < 2:
            print(f"[w{wid}] {g['scene']} {g['object']}: < 2 places exist in this scene, skipped", flush=True)
            continue
        base = EP_BASE_ARG + (PER_GROUP if EP_BASE_ARG == EP_BASE else 4 * n_starts) * g["gid"]   # v4 ids unchanged
        rng = np.random.default_rng(seed * 7919 + g["gid"])
        kept, tries, t0, stats = 0, 0, time.time(), [0] * len(g["targets"])
        while kept < n_starts and tries < 3 * n_starts and time.time() - t0 < 900:
            tries += 1
            ids = [base + 4 * kept + j for j, _ in tg]
            if all(e in have for e in ids):              # resumed: this start is already done
                kept += 1
                continue
            sim._cameras(True)
            sim.env.reset()                              # random placement from the scene's BDDL regions
            for _ in range(SETTLE_STEPS):
                sim.obs, _, _, _ = sim.env.step(NOOP.tolist())
            state = sim.env.env.sim.get_state().flatten()
            step0 = sim.env.env.timestep
            demos = []
            for j, t in tg:
                sim.obs = sim.env.set_init_state(state)  # the IDENTICAL start for every place
                sim.env.env.timestep, sim.env.env.done = step0, False
                sim._cameras(True)
                sim.obs = sim._observe()
                sim.set_custom_goal([[t["pred"], g["object"], t["target"]]])
                if sim.success():
                    continue
                try:
                    d = ScriptedPickPlace(sim, rng=rng).run(g["object"], t["target"])
                except Exception as e:  # noqa: BLE001
                    print(f"[w{wid}] {t['text']}: {type(e).__name__} {e}", flush=True)
                    continue
                if d["success"]:
                    demos.append((j, t, d))
            if len(demos) < 2:                           # not a contrast: skip this start
                continue
            for j, t, d in demos:
                ep = base + 4 * kept + j
                frames = {cam: torch.from_numpy(np.stack([f[cam] for f in d["frames"]])).permute(0, 3, 1, 2).contiguous()
                          for cam in ("scene", "wrist")}
                feats = encode_episode(None, enc, ep, cfg["data"]["n_aug_views"], size, cfg["seed"], frames=frames)
                tmp = cache / "episodes" / f"ep{ep}.tmp.npz"
                np.savez(tmp, scene=feats["scene"][:, :n_views], wrist=feats["wrist"][:, :n_views], state=d["states"],
                         action=d["actions"], task_index=np.int64(t["row"]), episode_index=np.int64(ep),
                         t_lift=np.int64(d["t_lift"]), combo=np.array(f"{g['scene']}|{t['text']}"),
                         text=np.array(t["text"]), group=np.int64(g["gid"]), start=np.int64(kept))
                tmp.replace(cache / "episodes" / f"ep{ep}.npz")
                stats[j] += 1
            kept += 1
        print(f"[w{wid}] {g['scene']} {g['object']}: {kept} starts kept in {tries} tries, demos per place {stats} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="outputs/compose/candidates.json")
    ap.add_argument("--candidates-aug", default="outputs/compose/candidates_aug.json")
    ap.add_argument("--plan", default="outputs/compose/plan_contrast.json")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--min-rate", type=float, default=0.5)
    ap.add_argument("--max-groups", type=int, default=80)
    ap.add_argument("--starts", type=int, default=12, help="kept start positions per group")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=35)
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--extra", nargs="*", default=None, help="Step 35c: build the groups from these candidate files only")
    ap.add_argument("--known-ok", action="store_true", help="Step 35c: allow sentences that are LIBERO tasks elsewhere")
    ap.add_argument("--ep-base", type=int, default=EP_BASE)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="only these group ids (smoke test)")
    args = ap.parse_args()
    if args.plan_only or not Path(args.plan).exists():
        build_plan(args)
        if args.plan_only:
            sys.exit(0)
    from ita.utils import load_config
    cache = Path(os.path.expanduser(load_config()["data"]["cache_dir"]))
    groups = json.load(open(args.plan))["groups"]
    if args.only is not None:
        groups = [g for g in groups if g["gid"] in args.only]
    if args.ep_base != EP_BASE:
        assert args.ep_base + 4 * args.starts * (max(g["gid"] for g in groups) + 1) <= 30000, "ids must stay ep2NNNN"
    else:
        assert args.starts * MAX_T <= PER_GROUP
    from transformers import AutoModel                 # download DINOv2 once, before the workers start
    AutoModel.from_pretrained(load_config()["encoders"]["vision"])
    t0 = time.time()
    w = min(args.workers, len(groups))
    split = [(i, groups[i::w], cache, args.seed, args.starts, args.views, args.ep_base) for i in range(w)]
    with get_context("spawn").Pool(w) as p:
        for _ in p.imap_unordered(worker, split):
            pass
    eps = []                                           # generated.json rebuilt from the files (all rounds + pairs)
    for f in sorted((cache / "episodes").glob("ep2[0-9][0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            eps.append({"episode": int(z["episode_index"]), "row": int(z["task_index"]), "text": str(z["text"]),
                        "combo": str(z["combo"]), "T": int(len(z["action"])), "t_lift": int(z["t_lift"])})
    json.dump({"episodes": eps}, open(cache / "generated.json", "w"), indent=1)
    n_pairs = sum(e["episode"] >= args.ep_base for e in eps)
    print(f"[contrast] {n_pairs} contrast demos; {len(eps)} generated demos in the cache "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
