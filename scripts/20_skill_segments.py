"""Step 29 · cut the demonstrations into skills: "pick up X" + "place it <where>" (no new data, no training).

Why: the composition test (Step 28) showed the model learned 111 WHOLE tasks: the object word picks a memorised
movement and the place word is mostly ignored. Cutting every pick-and-place demo at the gripper events gives short
skill pieces whose labels are shared across tasks: "place it on the stove" follows a bowl, a frying pan, a moka pot ...
so the cheapest way to fit them is a real "go there and release" skill.

How a demo is cut (gripper action: -1 open, +1 closed):
    pick  = start of the demo (or end of the previous place) .. grasp + lift   (eef 3 cm higher, at most 25 frames)
    place = end of the pick .. release + 8 frames (the last place runs to the end of the demo)
The sentence gives the labels (object, place): "put the bowl on the stove" -> "pick up the bowl" | "place it on the
stove". The place label says "it", not the object, so the same place skill is shared by every object.
A demo is used only if its number of grasps equals the number of (object, place) pairs in the sentence; everything
else (open / close / turn on / push / "... and close it", re-grasps) keeps only its full sentence.

    python scripts/20_skill_segments.py                 # cut + statistics -> <cache_dir>/skills.json, outputs/skills/
    python scripts/20_skill_segments.py --videos 20     # + check videos of cut demos (LIBERO-40 demos only)
"""

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ita.data.skills import LIFT_M, parse
from ita.utils import PROJECT_ROOT, load_config

LIFT_MAX, RELEASE_PAD, MIN_RUN = 25, 8, 3      # LIFT_M (3 cm) is shared with the test-time switch rule


def grasps(grip: np.ndarray) -> list[tuple[int, int]]:
    """(close frame, open frame) of every grasp; runs shorter than MIN_RUN frames (flicker) are ignored."""
    closed = grip > 0
    runs, t = [], 0
    while t < len(closed):
        if closed[t]:
            u = t
            while u < len(closed) and closed[u]:
                u += 1
            if u - t >= MIN_RUN:
                runs.append([t, u])
            t = u
        else:
            t += 1
    merged = []                                   # a short opening inside a grasp is the same grasp
    for r in runs:
        if merged and r[0] - merged[-1][1] < MIN_RUN:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def cut(state: np.ndarray, grip: np.ndarray, pairs: list[tuple[str, str]]) -> list[dict] | None:
    g = grasps(grip)
    if len(g) != len(pairs):
        return None
    T, segs, start = len(grip), [], 0
    for k, ((c, o), (obj, place)) in enumerate(zip(g, pairs)):
        z0, lift = state[c, 2], c
        while lift < min(o, c + LIFT_MAX) and state[lift, 2] < z0 + LIFT_M:
            lift += 1
        lift = max(lift, c + 5)
        end = T if k == len(pairs) - 1 else min(T, o + RELEASE_PAD)
        if not (start < c < lift < end):
            return None
        segs.append({"kind": "pick", "text": f"pick up {obj}", "start": start, "end": lift})
        segs.append({"kind": "place", "text": f"place it {place}", "start": lift, "end": end,
                     "object": obj})
        start = end
    return segs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", type=int, default=0, help="check videos of this many cut demos (LIBERO-40 only)")
    args = p.parse_args()

    cache = Path(os.path.expanduser(load_config()["data"]["cache_dir"]))
    texts = [str(t) for t in np.load(cache / "lang.npz", allow_pickle=True)["text"]]
    out = PROJECT_ROOT / "outputs" / "skills"
    out.mkdir(parents=True, exist_ok=True)

    parsed = {i: parse(t) for i, t in enumerate(texts)}
    segments, skipped, per_task = [], Counter(), defaultdict(lambda: [0, 0])
    files = sorted(glob.glob(str(cache / "episodes" / "ep*.npz")))
    for f in files:
        with np.load(f) as z:
            ep, task = int(z["episode_index"]), int(z["task_index"])
            pairs = parsed[task]
            per_task[task][1] += 1
            if pairs is None:
                skipped["not pick-and-place (keeps its full sentence only)"] += 1
                continue
            segs = cut(z["state"], z["action"][:, 6], pairs)
        if segs is None:
            skipped["grasps do not match the sentence (re-grasp etc.)"] += 1
            continue
        per_task[task][0] += 1
        for s in segs:
            segments.append({"episode": ep, "task": task, **s})

    # statistics: how many different objects each place skill is seen with (the point of the whole step)
    place_objs, pick_places = defaultdict(set), defaultdict(set)
    for s in segments:
        if s["kind"] == "place":
            place_objs[s["text"]].add(s["object"])
    for t, pairs in parsed.items():
        for obj, place in pairs or []:
            pick_places[f"pick up {obj}"].add(place)
    n_eps = len(files)
    n_cut = sum(v[0] for v in per_task.values())
    stats = {
        "episodes": n_eps, "episodes_cut": n_cut, "skipped": dict(skipped),
        "segments": len(segments), "pick_skills": len({s['text'] for s in segments if s['kind'] == 'pick'}),
        "place_skills": len(place_objs),
        "place_skill_objects": {k: sorted(v) for k, v in sorted(place_objs.items(), key=lambda kv: -len(kv[1]))},
        "pick_skill_places": {k: sorted(v) for k, v in sorted(pick_places.items(), key=lambda kv: -len(kv[1]))},
        "tasks": {texts[t]: {"cut": v[0], "demos": v[1], "pairs": parsed[t]} for t, v in sorted(per_task.items())},
    }
    for path in (cache / "skills.json", out / "skills.json"):
        path.write_text(json.dumps({"segments": segments, "stats": stats}, indent=1))

    print(f"[skills] {n_cut}/{n_eps} demos cut ({100 * n_cut / n_eps:.0f} %) -> {len(segments)} skill pieces; "
          f"{stats['pick_skills']} pick skills, {stats['place_skills']} place skills")
    for k, v in skipped.items():
        print(f"[skills] skipped: {v} demos, {k}")
    multi = [k for k, v in place_objs.items() if len(v) >= 2]
    print(f"[skills] place skills seen with >= 2 different objects: {len(multi)} of {len(place_objs)}")
    print("| place skill | different objects | objects |")
    print("|---|---|---|")
    for k, v in sorted(place_objs.items(), key=lambda kv: -len(kv[1])):
        print(f"| {k} | {len(v)} | {', '.join(sorted(v))[:110]} |")
    bad = [texts[t] for t, v in per_task.items() if parsed[t] is not None and v[0] < 0.7 * v[1]]
    if bad:
        print("[skills] pick-and-place tasks where < 70 % of demos could be cut:")
        for t in bad:
            print("   ", t)
    if args.videos:
        make_videos(segments, args.videos, out / "check_videos")
    print(f"[skills] saved {cache / 'skills.json'} and {out / 'skills.json'}")


def make_videos(segments: list[dict], n: int, out: Path) -> None:
    """Full demo, the current skill label written on the picture (pick = yellow, place = green)."""
    import cv2
    import imageio.v2 as imageio

    from ita.utils import chw_to_hwc_uint8, import_lerobot
    LeRobotDataset, _ = import_lerobot()
    out.mkdir(parents=True, exist_ok=True)
    by_ep = defaultdict(list)
    for s in segments:
        if s["episode"] < 10000:                     # LIBERO-90 raw videos are not on disk any more
            by_ep[s["episode"]].append(s)
    by_task = defaultdict(list)
    for ep, segs in by_ep.items():
        by_task[segs[0]["task"]].append(ep)
    # one demo per task, two-grasp tasks first, then the others in task order
    tasks = sorted(by_task, key=lambda t: (-len(by_ep[by_task[t][0]]), t))
    for t in tasks[:n]:
        ep = by_task[t][0]
        ds = LeRobotDataset("lerobot/libero", episodes=[ep])
        frames = []
        for i in range(len(ds)):
            im = np.concatenate([chw_to_hwc_uint8(ds[i]["observation.images.image"]),
                                 chw_to_hwc_uint8(ds[i]["observation.images.image2"])], axis=1)
            im = cv2.resize(np.ascontiguousarray(im), (im.shape[1] * 2, im.shape[0] * 2))
            seg = next((s for s in by_ep[ep] if s["start"] <= i < s["end"]), None)
            if seg:
                color = (255, 220, 0) if seg["kind"] == "pick" else (0, 230, 90)
                cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(im, seg["text"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            frames.append(im)
        name = f"task{t:03d}_ep{ep:04d}.mp4"
        imageio.mimsave(out / name, frames, fps=10)
        print(f"[skills] video {name}: " + " | ".join(f"{s['text']} [{s['start']}-{s['end']})" for s in by_ep[ep]))


if __name__ == "__main__":
    main()
