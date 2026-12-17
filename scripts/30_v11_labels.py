"""Prepare separate V11 placement labels without touching the original cache."""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ita.data.skills import load_segments, plan


def named(pick, place):
    if not pick.startswith("pick up the ") or not place.startswith("place it "):
        raise ValueError((pick, place))
    return "place " + pick[len("pick up "):] + place[len("place it"):]


def variants(segments, train):
    """Split training segments within each object/destination, holding frame counts fixed."""
    picks, groups, a, b = {}, defaultdict(list), {}, {}
    for s in segments:
        ep = s["episode"]
        if s["kind"] == "pick":
            picks[ep, s["end"]] = s["text"]
    for s in segments:
        if s["kind"] != "place":
            continue
        ep, t = s["episode"], s["start"]
        text = named(picks[ep, t], s["text"])
        key = f"{ep}/{t}"
        assert key not in a
        a[key] = b[key] = text
        if ep in train:
            groups[text].append((key, s["text"]))
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
        for key, generic in group[:len(group)//2]:
            b[key] = generic
    return a, b


def main():
    from ita.data.language import build_skill_bank
    from ita.utils import load_config

    root = Path("outputs/v11").resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cache = Path(cfg["data"]["cache_dir"]).expanduser()
    ids = json.loads(Path("outputs/regression_gen_v4a/split.json").read_text())["train"]
    source = {r["episode"]: r for r in json.loads((cache/"generated.json").read_text())["episodes"]}
    gen = [source[e] for e in ids if e >= 20000]
    assert len(gen) == 3047
    tests = json.loads(Path("outputs/compose/plan.json").read_text())["test"]
    excluded = {t["text"] for t in tests} | {named(*plan(t["text"])) for t in tests}
    assert len(excluded) == 18
    segments = load_segments(cache)
    for r in gen:
        pick, place = plan(r["text"])
        segments.extend([dict(episode=r["episode"], kind="pick", text=pick, end=r["t_lift"]),
                         dict(episode=r["episode"], kind="place", text=place, start=r["t_lift"], end=r["T"])])
    a, b = variants(segments, set(ids))
    assert not excluded.intersection(a.values())
    assert not excluded.intersection(r["text"] for r in gen)
    print("Placement segments", len(a), "distinct named placements", len(set(a.values())),
          "generic training segments in B", sum(a[k] != b[k] for k in a))
    bank = build_skill_bank(cache, cfg["encoders"]["text"], sorted(set(a.values())), seed=42,
                            name=str(root/"bank.npz"), base="lang_bank_gen_r3.npz", exclude=excluded)
    with np.load(bank, allow_pickle=True) as z:
        text = z["text"]
        assert not excluded.intersection(text.flat)
        assert all(text[r["row"], 0] == r["text"] for r in gen)
    for key, data in [("A", a), ("B", b), ("generated", {"episodes": gen})]:
        (root/f"{key}.json").write_text(json.dumps(data))
    print("V11 labels ready. All nine test commands and named placements excluded.")


if __name__ == "__main__":
    main()
