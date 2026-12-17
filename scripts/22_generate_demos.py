"""Step 34b: generate scripted demos of NEW object -> place combinations and add them to the feature cache.

Input: outputs/compose/plan.json (written by scripts/23_compose_plan.py): the combinations to GENERATE (never the
held-out test combinations). For each combination, the scripted robot (ita/data/scripted.py) runs from random object
placements (LIBERO's own placement sampler, env.reset(), not the 50 fixed start states) until `--per-combo` demos
succeed (the simulator's success test, so every kept demo really ends with the object on / in the place).
Each worker process runs its own simulator and encodes its demos right away with the same DINOv2 + 4 augmented views
as every other episode (ita.data.embed.encode_episode), so only features are written (~1 MB per demo).

Output, next to the human demos:
    <cache>/episodes/ep2NNNN.npz        id 20000 + n, task_index = the sentence's row in the language bank
    <cache>/generated.json              per episode: combination, sentence, bank row, pick / place cut (skills)

    python scripts/22_generate_demos.py --per-combo 15 --workers 12
Resumable: finished episodes are listed in generated.json and skipped.
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
EP_OFFSET = 20000


def worker(args):
    import time
    wid, jobs, cache, seed, max_tries, args_views = args
    import torch
    from ita.data.embed import DinoEncoder, encode_episode
    from ita.data.scripted import ScriptedPickPlace
    from ita.eval.rollout import NOOP, SETTLE_STEPS
    from ita.eval.sim import LiberoSim
    from ita.utils import load_config
    cfg = load_config()
    enc = DinoEncoder(cfg["encoders"]["vision"], "cuda")
    n_views, size = cfg["data"]["n_aug_views"], cfg["encoders"]["image_size"]
    sim, done = LiberoSim(), []
    for job in jobs:                       # job: combination + the episode ids it must fill
        c, ids = job["combo"], job["ids"]
        if c.get("bddl"):
            sim.load_bddl(c["bddl"])                       # round 2: a scene with extra objects
        else:
            sim.load(c["suite"], c["task"])
        rng = np.random.default_rng(seed * 7919 + ids[0])
        k, tries = 0, 0
        t_start = time.time()
        while k < len(ids) and tries < max_tries * len(ids) and time.time() - t_start < 600:   # <= 10 min/combination
            tries += 1
            sim._cameras(True)
            sim.env.reset()                                   # random placement from the scene's BDDL regions
            for _ in range(SETTLE_STEPS):
                sim.obs, _, _, _ = sim.env.step(NOOP.tolist())
            sim.set_custom_goal([[c["pred"], c["object"], c["target"]]])
            if sim.success():
                continue
            try:
                d = ScriptedPickPlace(sim, rng=rng).run(c["object"], c["target"])
            except Exception as e:  # noqa: BLE001
                print(f"[w{wid}] {c['text']}: {type(e).__name__} {e}", flush=True)
                continue
            if not d["success"]:
                continue
            ep = ids[k]
            frames = {cam: torch.from_numpy(np.stack([f[cam] for f in d["frames"]])).permute(0, 3, 1, 2).contiguous()
                      for cam in ("scene", "wrist")}
            feats = encode_episode(None, enc, ep, n_views, size, cfg["seed"], frames=frames)
            tmp = cache / "episodes" / f"ep{ep}.tmp.npz"
            v = args_views                                    # keep the first v views (view 0 = clean)
            np.savez(tmp, scene=feats["scene"][:, :v], wrist=feats["wrist"][:, :v], state=d["states"], action=d["actions"],
                     task_index=np.int64(c["row"]), episode_index=np.int64(ep), t_lift=np.int64(d["t_lift"]),
                     combo=np.array(c["key"]), text=np.array(c["text"]))
            tmp.replace(cache / "episodes" / f"ep{ep}.npz")
            done.append({"episode": ep, "combo": c["key"], "text": c["text"], "row": c["row"], "T": len(d["actions"]),
                         "t_lift": int(d["t_lift"])})
            k += 1
        print(f"[w{wid}] {c['text']} ({c['scene']}): {k}/{len(ids)} demos in {tries} tries", flush=True)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="outputs/compose/plan.json")
    ap.add_argument("--per-combo", type=int, default=15)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tries", type=int, default=4, help="give up after per-combo x this many attempts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--views", type=int, default=4, help="views stored per frame (2 halves the disk; the dataset "
                    "repeats them to 4 when loading)")
    args = ap.parse_args()
    from ita.utils import load_config
    cache = Path(os.path.expanduser(load_config()["data"]["cache_dir"]))
    plan = json.load(open(args.plan))
    meta_path = cache / "generated.json"
    have = {int(f.stem[2:]) for f in (cache / "episodes").glob("ep[2-9][0-9][0-9][0-9][0-9].npz")}
    from transformers import AutoModel                 # download DINOv2 once, before the workers start
    AutoModel.from_pretrained(load_config()["encoders"]["vision"])
    jobs = []
    for i, c in enumerate(plan["generate"]):           # fixed ids per combination: resumable, reproducible
        ids = [EP_OFFSET + c.get("id_base", i * 100) + j for j in range(args.per_combo)]
        todo = [e for e in ids if e not in have]
        if todo:
            jobs.append({"combo": c, "ids": todo})
    print(f"{len(plan['generate'])} combinations, {sum(len(j['ids']) for j in jobs)} demos to generate", flush=True)
    t0 = time.time()
    # Spread the combinations over the workers (round robin), one simulator + encoder per worker.
    split = [(w, jobs[w::args.workers], cache, args.seed, args.max_tries, args.views) for w in range(args.workers)]
    with get_context("spawn").Pool(args.workers) as p:
        for _ in p.imap_unordered(worker, split):
            pass
    # The list of generated episodes is rebuilt from the files themselves (each one stores its own metadata).
    eps = []
    for f in sorted((cache / "episodes").glob("ep[2-9][0-9][0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            eps.append({"episode": int(z["episode_index"]), "row": int(z["task_index"]), "text": str(z["text"]),
                        "combo": str(z["combo"]), "T": int(len(z["action"])), "t_lift": int(z["t_lift"])})
    json.dump({"episodes": eps}, open(meta_path, "w"), indent=1)
    print(f"[gen] {len(eps)} generated demos in the cache ({(time.time() - t0) / 60:.1f} min)", flush=True)
