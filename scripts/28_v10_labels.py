"""V10: reuse the original v4a split, cutting scripted skills like human skills."""
import json
import runpy
from pathlib import Path

import numpy as np

from ita.utils import load_config


def main():
    cache = Path(load_config()["data"]["cache_dir"]).expanduser()
    out = Path("outputs/v10")
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    split = read(Path("outputs/regression_gen_v4a/split.json"))
    test = {r["text"] for r in read(Path("outputs/compose/plan.json"))["test"]}
    gen = {r["episode"]: r for r in read(cache / "generated.json")["episodes"]}
    cut = runpy.run_path("scripts/20_skill_segments.py")["cut"]
    with np.load(cache / "lang_bank_gen.npz", allow_pickle=True) as z:
        texts = z["text"][:, 0]
    rows, changes = [], []
    for ep in split["train"]:
        if ep < 20000:
            continue
        r = gen[ep]
        assert r["text"] not in test and ep not in split["val"], ep
        with np.load(cache / "episodes" / f"ep{ep}.npz") as z:
            assert r["text"] == str(z["text"]) == texts[int(z["task_index"])], ep
            state, action = z["state"], z["action"]
            assert len(state) == len(action) == r["T"] and int(z["t_lift"]) == r["t_lift"]
        pieces = cut(state, action[:, 6], [("object", "destination")])
        assert pieces and pieces[0]["end"] == pieces[1]["start"], ep
        old, new = r["t_lift"], pieces[0]["end"]
        close = int(np.argmax(action[:, 6] > 0))
        changes.append([old-new, state[old, 2]-state[close, 2], state[new, 2]-state[close, 2]])
        rows.append(dict(r, t_lift=new, original_t_lift=old))
    assert len(rows) == len({r["episode"] for r in rows}) == 3047
    stats = dict(episodes=len(rows), changed=int(np.count_nonzero(np.array(changes)[:, 0])),
                 median_frames_earlier=float(np.median(np.array(changes)[:, 0])),
                 median_lift_cm_before_after=(100*np.median(np.array(changes)[:, 1:], axis=0)).tolist(),
                 total_frames=sum(r["T"] for r in rows))
    print(stats)
    (out / "labels.json").write_text(json.dumps(dict(stats=stats, episodes=rows)))


if __name__ == "__main__":
    main()
