"""Run the scripted demonstrator in random scenes, save videos and a summary.

    python scripts/v2_demo.py --n 20 --out work/v2_demo --video
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_sim import EnvConfig, HouseEnv, SceneError  # noqa: E402
from ita_sim.expert import Expert  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split", default="train", choices=["train", "val", "test"])
p.add_argument("--room", type=int)
p.add_argument("--skill", choices=["pick", "place"])
p.add_argument("--task", help='one exact task: "bowl" or "egg,in,bowl"')
p.add_argument("--out", default="work/v2_demo")
p.add_argument("--video", action="store_true")
a = p.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
w = a.task.split(",") if a.task else None
words = None if not w else (w[0], w[2], w[1]) if len(w) == 3 else (w[0], None, "")
env = HouseEnv(EnvConfig(split=a.split, images=a.video))
rows = []
for seed in range(a.seed, a.seed + a.n):
    t0, frames = time.time(), []
    try:
        env.reset(seed, room=a.room, skill=a.skill, words=words)
    except SceneError as e:
        print(e, flush=True)
        rows.append(dict(seed=seed, scene=False))
        continue
    t1 = time.time()
    r = Expert(env).run((lambda o, *_: frames.append(np.hstack([o["scene"], o["wrist"]]))) if a.video else None)
    t = env.task
    rows.append(dict(seed=seed, scene=True, room=env.scene.room, skill=t.skill, target=t.target.item.name,
                     relation=t.relation, command=t.command, success=bool(r["success"]), hits=r["hits"],
                     hit_what=sorted(set(env.hits)), steps=r["steps"], why=r["why"],
                     setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1), rejected=env.rejected))
    print(rows[-1], flush=True)
    if a.video and frames:
        import imageio
        tag = "ok" if r["success"] and not r["hits"] else "hit" if r["success"] else "fail"
        imageio.mimsave(out / f"{seed:05d}_{tag}_{t.command.replace(' ', '_')}.mp4", frames, fps=15)
env.close()
(out / "summary.json").write_text(json.dumps(rows, indent=1))
ran = [r for r in rows if r["scene"]]
print(f"scenes {len(ran)}/{len(rows)}, success {sum(r['success'] for r in ran)}/{len(ran)}, "
      f"success without collision {sum(r['success'] and not r['hits'] for r in ran)}/{len(ran)}")
for key in ("skill", "relation", "target"):
    c = collections.Counter((r[key].rsplit("_", 1)[0], r["success"]) for r in ran)
    print(key, {k: f"{c[k, True]}/{c[k, True] + c[k, False]}" for k in sorted({k for k, _ in c})})
print("rejected scenes", collections.Counter(w for r in ran for w in r["rejected"]).most_common(8))
