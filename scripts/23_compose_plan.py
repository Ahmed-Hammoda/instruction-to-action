"""Step 34c: split the new object -> place combinations into a held-out TEST set and a set to GENERATE demos for,
and add the generated demos' sentences to the language bank.

Rules (so the test stays a real composition test):
- TEST combinations are never generated, never trained, and their sentences never appear as variants in the bank.
- Every TEST object is moved to some other place in training (human or generated demos), and every TEST place
  receives some other object in training: the robot has seen both parts, never together.
- Only combinations the scripted robot can do (>= 50 % in scripts/21_compose_candidates.py) are generated.

    python scripts/23_compose_plan.py                 # -> outputs/compose/plan.json + <cache>/lang_bank_gen.npz
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita.data.skills import plan  # noqa: E402

# Held-out test: (scene, sentence). One or two per environment, chosen so that the object AND the place are each
# trained with other partners (checked below).
TEST = [
    ("GOAL_KITCHEN", "put the cream cheese on the stove"),
    ("GOAL_KITCHEN", "put the wine bottle on the plate"),
    ("SPATIAL_KITCHEN", "put the cookie box on the stove"),
    ("KITCHEN_SCENE5", "put the ketchup on the plate"),
    ("KITCHEN_SCENE10", "put the chocolate pudding on top of the cabinet"),
    ("LIVING_ROOM_SCENE6", "put the chocolate pudding on the plate"),
    ("STUDY_SCENE1", "put the yellow and white mug in the left compartment of the caddy"),
    ("STUDY_SCENE3", "put the white mug in the back compartment of the caddy"),
    ("STUDY_SCENE4", "put the black book on top of the shelf"),
]


def typ(n: str) -> str:
    return re.sub(r"_\d+", "", n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="outputs/compose/candidates.json")
    ap.add_argument("--out", default="outputs/compose/plan.json")
    ap.add_argument("--min-rate", type=float, default=0.5)
    ap.add_argument("--no-bank", action="store_true", help="only write the plan")
    ap.add_argument("--round2", default=None, help="candidates of the scenes with extra objects "
                    "(scripts/25 + 21 --scenes): appended to the round-1 plan, which is kept as it is")
    ap.add_argument("--max-per-sentence", type=int, default=3, help="round 2: at most this many scenes per sentence")
    args = ap.parse_args()
    data = json.load(open(args.candidates))
    trained = {tuple(p) for p in data["trained_pairs"]}
    cands = data["candidates"]
    key = lambda c: (c["scene"], c["text"])                                  # noqa: E731
    by_key = {key(c): c for c in cands}
    missing = [t for t in TEST if t not in by_key]
    assert not missing, f"test combinations not among the candidates: {missing}"
    test = [by_key[t] for t in TEST]
    # Never generate a sentence that is already a trained LIBERO task (same words, e.g. "put the wine bottle on top of
    # the cabinet" with another kitchen's cabinet): it would not be a new combination for the robot.
    from ita.data.embed import sim_task_names
    known = {n.lower() for s in ("libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90")
             for n in sim_task_names(s)}
    gen = [c for c in cands if key(c) not in set(TEST) and c["rate"] >= args.min_rate and c["text"] not in known]
    assert not [t for _, t in TEST if t in known], "a test sentence is a trained task"

    if args.round2:                          # round 2: keep round 1 (same order -> same episode ids and bank rows)
        r1 = json.load(open(args.out))
        gen = r1["generate"]
        test_pairs = {(typ(c["object"]), typ(c["target"])) for c in test}
        test_texts = {t for _, t in TEST}
        have = {c["text"] for c in gen}
        per_text, gen2 = {}, []
        for c in sorted(json.load(open(args.round2))["candidates"], key=lambda c: -c["rate"]):
            if (c["rate"] < args.min_rate or (typ(c["object"]), typ(c["target"])) in test_pairs
                    or c["text"] in test_texts or c["text"] in known):
                continue
            if per_text.get(c["text"], 0) >= args.max_per_sentence:   # spread over scenes, not 20x the same sentence
                continue
            per_text[c["text"]] = per_text.get(c["text"], 0) + 1
            c["id_base"] = 2000 + 10 * len(gen2)                       # episode ids 22000.., 10 per combination
            gen2.append(c)
        gen = gen + gen2
        print(f"[plan] round 2: + {len(gen2)} combinations in scenes with extra objects "
              f"({len({c['text'] for c in gen2} - have)} new sentences)")
    # Coverage check: each test object goes somewhere else in training, each test place gets something else.
    pairs = trained | {(typ(c["object"]), typ(c["target"])) for c in gen}
    for c in test:
        o, t = typ(c["object"]), typ(c["target"])
        other_places = sorted({b for a, b in pairs if a == o and b != t})
        other_objects = sorted({a for a, b in pairs if b == t and a != o})
        flag = "" if other_places and other_objects else "   <-- WEAK: a part is never trained"
        print(f"TEST {c['scene']:20s} {c['text']:70s} rate {c['rate']:.2f} | object also -> {len(other_places)} "
              f"places, place also <- {len(other_objects)} objects{flag}")
    for c in gen:
        c["key"] = f"{c['scene']}|{c['text']}"
        assert plan(c["text"]), f"not parsed into skills: {c['text']}"
    print(f"\n{len(test)} test combinations, {len(gen)} combinations to generate:")
    for c in gen[: 40]:
        print(f"  GEN {c['scene']:20s} {c['text']:70s} rate {c['rate']:.2f}")
    if len(gen) > 40:
        print(f"  ... {len(gen) - 40} more")

    if not args.no_bank:                     # bank rows for the generated sentences and their skill sentences
        from ita.data.language import build_skill_bank
        from ita.utils import load_config
        import numpy as np
        cfg = load_config()
        texts = []
        for c in gen:
            for t in [c["text"]] + plan(c["text"]):
                if t not in texts:
                    texts.append(t)
        cache = Path(os.path.expanduser(cfg["data"]["cache_dir"]))
        if args.round2:                       # round 2 appends to the round-1 bank (its rows stay the same)
            os.replace(cache / "lang_bank_gen.npz", cache / "lang_bank_gen_r1.npz")
            base = "lang_bank_gen_r1.npz"
        else:
            base = "lang_bank_skills.npz"
        path = build_skill_bank(cfg["data"]["cache_dir"], cfg["encoders"]["text"], texts, seed=2,
                                name="lang_bank_gen.npz", base=base,
                                exclude={t for _, t in TEST} | {s for _, t in TEST for s in plan(t)})
        z = np.load(path, allow_pickle=True)
        row_of = {str(t): r for r, t in enumerate(z["text"][:, 0])}
        for c in gen:
            c["row"] = row_of[c["text"]]
        leaked = {str(v) for v in z["text"].flatten()} & {t for _, t in TEST}
        assert not leaked, f"test sentences in the bank: {leaked}"
        print(f"[plan] bank {path.name}: {len(z['text'])} rows; test sentences in the bank: 0")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"test": test, "generate": gen}, open(args.out, "w"), indent=1)
    print(f"[plan] -> {args.out}")
