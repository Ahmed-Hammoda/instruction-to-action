"""Combinations that are never used for training, to test if the policy can do something it was never shown.

Every object and every kind of task still occurs in training, only these exact combinations do not. "in" exists with 4
objects (all into the bowl) and "on" with 10 (all onto the plate), so only 1 and 2 of them can be spared.
"""
import json
from pathlib import Path

HELD_OUT = [tuple(x) for x in json.loads(Path(__file__).with_suffix(".json").read_text())]      # (object, destination, relation)



def is_held_out(target, dest, relation) -> bool:
    return (target, dest, relation) in HELD_OUT


def choose_words(rng, available, can_pick, combos: str = "all"):
    """A task for a test. combos: all, known (only combinations from training) or new (only those left out)."""
    from ita_sim.tasks import balanced_words
    if combos == "new":
        usable = [c for c in HELD_OUT if c[0] in can_pick and c[1] in available]
        relation = str(rng.choice(sorted({c[2] for c in usable})))
        usable = [c for c in usable if c[2] == relation]
        return usable[rng.integers(len(usable))]
    while True:
        words = balanced_words(rng, available, can_pick)
        if combos == "all" or not is_held_out(*words):
            return words
