"""The tasks: what is asked, in words, and how to tell that it is done."""
from dataclasses import dataclass

import numpy as np

from ita_sim.assets import HIDDEN, KINDS, LIB_KINDS, NEW_CLASH, NEW_KINDS, TOO_THIN, WORK_KINDS, alike
from ita_sim.scene import Placed, Scene

PICK = ["pick up the {a}", "lift the {a}", "grab the {a}", "take the {a}"]
PLACE = {
    "on": ["put the {a} on the {b}", "place the {a} on the {b}", "pick up the {a} and put it on the {b}"],
    "in": ["put the {a} in the {b}", "place the {a} in the {b}", "pick up the {a} and put it in the {b}"],
    "next to": ["put the {a} next to the {b}", "place the {a} beside the {b}", "move the {a} next to the {b}"],
}
# More ways to say it (scenes with EnvConfig.many). The first ones are the same as above.
PICK_MANY = PICK + ["pick the {a} up", "get the {a}", "grasp the {a}", "pick up the {a} please", "raise the {a}", "please take the {a}"]
PLACE_MANY = {
    "on": PLACE["on"] + ["set the {a} on the {b}", "take the {a} and put it on the {b}", "lay the {a} on the {b}", "move the {a} onto the {b}", "please put the {a} on the {b}"],
    "in": PLACE["in"] + ["drop the {a} in the {b}", "take the {a} and put it in the {b}", "put the {a} into the {b}", "move the {a} into the {b}", "please put the {a} in the {b}"],
    "next to": PLACE["next to"] + ["put the {a} beside the {b}", "place the {a} next to the {b}", "take the {a} and put it next to the {b}", "set the {a} beside the {b}", "please move the {a} next to the {b}"],
}
LIFT = 0.08                    # metres
NEXT_TO = 0.10                 # largest gap that still counts as "next to"
ROUND = {"apple", "egg", "potato", "tomato", "ball", "avocado", "baseball", "tennis ball", "golf ball", "christmas ornament", "lemon", "walnut", "onion", "garlic", "stone", "dice", "mushroom", "bell pepper"}   # may roll a little: for them "fallen over" means nothing
LEAN = 0.04                    # heights come from a box around the object; when it leans, the box reaches lower than the object


@dataclass
class Task:
    skill: str                 # "pick" or "place"
    target: Placed
    dest: Placed | None
    relation: str              # "", "on", "in", "next to"
    command: str
    start_z: float = 0.0
    start_xy: tuple = ()       # where target and destination stood at the start

    def begin(self, scene: Scene):
        self.start_z = scene.z_range(self.target)[0]
        self.start_xy = tuple(scene.centre(p)[:2].copy() for p in (self.target, self.dest) if p)

    def done(self, scene: Scene) -> bool:
        a, b = self.target, self.dest
        if self.skill == "pick":
            return scene.z_range(a)[0] > self.start_z + LIFT and scene.touching(a)
        if scene.touching(a) or np.linalg.norm(scene.d.cvel[a.body][3:]) > 0.05:
            return False                                             # still held or still moving
        if scene.tilt(b) > 20 and b.item.word not in ROUND:
            return False
        gap = np.linalg.norm(scene.centre(a)[:2] - scene.centre(b)[:2])
        low, (b_low, b_high) = scene.z_range(a)[0], scene.z_range(b)
        if self.relation == "next to":
            moved, other = (np.linalg.norm(scene.centre(p)[:2] - xy) for p, xy in zip((a, b), self.start_xy))
            if moved <= other:
                return False                                         # it brought the other object to this one
            return bool(gap < a.radius + b.radius + NEXT_TO and -LEAN < low - scene.spot.height < 0.025)
        half = b.size[:2].min() / 2
        height_ok = low < (b_high - 0.01 if self.relation == "in" else b_high + 0.03)
        return bool(gap < 0.75 * half and low > b_low - LEAN and height_ok and scene.touching(a, b))


def sample_words(rng, skill: str, available: set[str], can_pick: set[str]) -> tuple[str, str | None, str]:
    """Random (target, destination, relation) that makes sense."""
    pickable = sorted(can_pick)
    if skill == "pick":
        return str(rng.choice(pickable)), None, ""
    pairs = []
    for b in sorted(available):
        for a in pickable:
            if a == b:
                continue
            pairs.append((a, b, "next to"))
            holds = KINDS[b].holds
            if (holds == "on" and a != "bowl") or (holds == "in" and KINDS[a].small):
                pairs += [(a, b, holds)] * 6                         # favour the harder "on" and "in"
    return pairs[rng.integers(len(pairs))]


def balanced_words(rng, available: set[str], can_pick: set[str]) -> tuple[str, str | None, str]:
    """Like sample_words, but with a fixed share for every kind of task, for making training data."""
    relation = str(rng.choice(["", "on", "in", "next to"], p=[0.25, 0.25, 0.25, 0.25]))
    if not relation:
        return str(rng.choice(sorted(can_pick))), None, ""
    pairs = [(a, b) for a in sorted(can_pick) for b in sorted(available) if a != b and (
        relation == "next to" or (KINDS[b].holds == relation
                                  and (KINDS[a].small if relation == "in" else a != "bowl")))]
    a, b = pairs[rng.integers(len(pairs))]
    return a, b, relation


def new_words(rng, available: set[str]) -> tuple[str, str | None, str]:
    """A task with an object the policy has never seen. The place is one it knows, so only the object is new."""
    relation = str(rng.choice(["", "on", "in", "next to"]))
    a = str(rng.choice([w for w, k in NEW_KINDS.items() if w not in TOO_THIN and (relation != "in" or k.small)]))
    if not relation:
        return a, None, ""
    clash = NEW_CLASH.get(a, ())
    return a, str(rng.choice([b for b in sorted(available) if b not in clash and relation in ("next to", KINDS[b].holds)])), relation


SHELF = dict(library=0.80, work=0.10, new=0.06, old=0.04)       # from where the wanted object of many_words comes


def many_words(rng, left_out=()) -> tuple[str, str | None, str]:
    """A task with any of all the objects (EnvConfig.many). left_out: tasks that are kept for tests."""
    shelves = dict(library=LIB_KINDS, work=WORK_KINDS, new=NEW_KINDS, old=KINDS)
    while True:
        relation = str(rng.choice(["", "on", "in", "next to"], p=[0.31, 0.21, 0.17, 0.31]))
        shelf = shelves[str(rng.choice(list(SHELF), p=list(SHELF.values())))]
        fits = [w for w, k in shelf.items() if k.grasp != "none" and w not in TOO_THIN and w not in HIDDEN and (relation != "in" or k.small) and (relation != "on" or w != "bowl")]
        if not fits:
            continue
        a = str(rng.choice(fits))
        if not relation:
            return a, None, ""
        goals = [w for w, k in {**KINDS, **WORK_KINDS}.items() if k.holds == relation] if relation != "next to" else \
            [w for w in {**KINDS, **WORK_KINDS} if rng.random() < 0.3] + [w for w in {**NEW_KINDS, **LIB_KINDS} if rng.random() < 0.15]
        goals = [w for w in goals if w != a and w not in alike(a) and w not in HIDDEN and (a, w, relation) not in left_out]
        if goals:
            return a, str(rng.choice(goals)), relation


def command(rng, skill, a, b, relation, many: bool = False) -> str:
    texts = (PICK_MANY if many else PICK) if skill == "pick" else (PLACE_MANY if many else PLACE)[relation]
    return str(rng.choice(texts)).format(a=a, b=b)
