"""The final test of version 3: the same exam for every arm.

paper() lists all questions. The same call always gives the same list, so a test can stop and go on, and two models get the
same scenes. begin() builds the scene of one question. What each group asks:

    new_rooms    pick up, in, on, next to, with tasks this arm was trained on, in rooms and with models it never saw
    known_rooms  the same in training rooms, to see if it only learned the rooms by heart
    new_combos   the object and the place are known, but not together: never trained at all, or only with other arms
    new_objects  the ten hidden kinds (assets.HIDDEN)
    moves        open, close and press
    jobs         whole jobs of cases.py, every form of them on its own
    job_words    some scenes of moves and jobs again, asked in words that no demo has
    words        one scene, four sentences: normal, new wording, spelling mistakes, and another object asked for
    hard         the scenes of lessons.py, half of them in training rooms
    own_end      the policy must say itself when it is done

Not part of the test, only when asked for (EXTRA):
    skills       the general skills of skills.py with places that no demo has
    kept         the same with kinds of objects that no demo has with this skill

Nothing here is used for training. The split "test" is for the last test only; to choose a model take "val".
"""
import json
import zlib
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ita_sim import assets, cases, lessons, places, skills, tasks
from ita_sim.arms import ARMS
from ita_sim.env import EnvConfig, HouseEnv, SceneError

ALL_ARMS = tuple(ARMS)
RELATIONS = ("", "in", "on", "next to")
SHELVES = dict(old=0.25, new=0.15, work=0.20, library=0.40)       # how often the wanted object is of each group of kinds
MOVES = {"open the valve": ("valve", "open", 25), "close the valve": ("valve", "close", 25), "open the machine": ("machine", "open", 25),
         "close the machine": ("machine", "close", 25), "start the machine": ("machine", "start", 10),
         "close the toolbox": ("toolbox", "", 25), "press a button": ("button", "", 25)}
JOBS = {"pack": ("pack", "", 25), "sort": ("sort", "", 25), "fit on a pin": ("fit", "", 25), "change the battery": ("battery", "", 25),
        "load the machine": ("machine", "load", 15), "unload the machine": ("machine", "unload", 15),
        "test a part": ("test", "test", 20), "put in the tester": ("test", "put", 10), "sort by the lamp": ("test", "sort", 10),
        "make a kit": ("kit", "", 25), "fill the rack": ("rack", "", 25), "stack boxes": ("stack", "", 25), "feed the belt": ("feed", "", 25)}
ASKED_ANEW = 4                                                     # scenes per move and job that come again in other words
VARIANTS = ("normal", "new wording", "spelling", "other object")
GROUPS = ("new_rooms", "known_rooms", "new_combos", "new_objects", "moves", "jobs", "job_words", "words", "hard", "own_end")
EXTRA = ("skills", "kept")

# Sentences that are in no demo (tests/test_exam.py checks that).
SAY = {
    "": ["can you pick up the {a}", "i want you to lift the {a}", "hold up the {a}", "take hold of the {a} and lift it", "could you grab that {a} for me", "bring the {a} up"],
    "in": ["can you put the {a} inside the {b}", "the {a} goes in the {b}", "i want the {a} in the {b}", "leave the {a} in the {b}", "in the {b}, put the {a}"],
    "on": ["can you put the {a} on top of the {b}", "the {a} goes on the {b}", "i want the {a} on the {b}", "leave the {a} on the {b}", "on the {b}, put the {a}"],
    "next to": ["can you put the {a} close to the {b}", "the {a} goes beside the {b}", "i want the {a} near the {b}", "leave the {a} by the {b}", "next to the {b}, put the {a}"],
}
SAY_JOB = {
    "open the valve": ["let the water through the pipe", "can you open that valve", "i need the valve open"],
    "close the valve": ["stop the flow in the pipe", "can you close that valve", "i need the valve closed"],
    "open the machine": ["can you open up the machine", "i need the cover open", "push the cover open"],
    "close the machine": ["can you close up the machine", "i need the cover closed", "push the cover shut"],
    "start the machine": ["can you start the machine", "get the machine going", "make the machine run"],
    "close the toolbox": ["can you close the toolbox", "i need the toolbox closed", "the toolbox is open, shut it"],
    "press a button": ["can you press the {colour} button", "i need the {colour} button pressed", "give the {colour} button a push"],
    "pack": ["can you pack the {as} for me", "the box needs more {as}, fill it up", "keep putting {as} in until the box is full"],
    "sort": ["one {a} is rusty, take it out", "can you remove the {a} with rust", "get rid of the rusty {a}"],
    "fit on a pin": ["can you put the {a} over the pin", "the {a} goes on the pin", "drop the {a} onto the pin"],
    "change the battery": ["the battery is empty, change it", "can you swap the old battery for the new one", "the device needs a new battery"],
    "load the machine": ["can you load the {a} and run the machine", "the {a} goes in the machine, then start it", "get the machine going with the {a}"],
    "unload the machine": ["can you take the {a} out and put it on the tray", "the {a} is ready, take it out of the machine", "empty the machine"],
    "test a part": ["can you test the {a} for me", "find out if the {a} works and sort it", "is the {a} good or bad, put it in the right box"],
    "put in the tester": ["can you put the {a} in the tester", "the {a} goes in the tester", "leave the {a} in the tester"],
    "sort by the lamp": ["look at the lamp and sort the {a}", "the lamp shows the result, put the {a} where it belongs", "can you put the {a} in the correct box"],
    "make a kit": ["can you put {text} into the kit tray", "the kit needs {text}", "get me a kit with {text}"],
    "fill the rack": ["can you put the {tube} in the rack", "the {tube} should be in the rack", "clean up the {tube}, use the rack"],
    "stack boxes": ["can you put the {box} on the pallet", "the {box} should go on the pallet", "get the {box} onto the pallet"],
    "feed the belt": ["can you put the {part} on the belt", "the {part} should go on the belt", "take the {part} out of the box and onto the belt"],
}


@dataclass(frozen=True)
class Question:
    id: str                    # group/cell/number/arm, the same in every run
    group: str
    cell: str                  # what exactly is asked within the group
    k: int                     # number within the cell; small ones come first when only a share is asked
    arm: str
    split: str                 # rooms: train, val or test
    seed: int
    variant: str = ""          # one of VARIANTS, for "words"

    def row(self) -> dict:
        return asdict(self)


def _cells(arm: str):
    """(group, cell, how many, how many belong together)"""
    can = cases.can(arm)
    for r in RELATIONS:
        yield "new_rooms", r or "pick", 60, 1
    for r in RELATIONS:
        yield "known_rooms", r or "pick", 30, 1
    # Every arm learned nearly all of "in" (always the bowl) and "on" (plate and tray): only three such tasks were left out.
    for r, n in (("in", 5), ("on", 10), ("next to", 45)):
        yield "new_combos", f"never/{r}", n, 1
    yield "new_combos", "other arms/next to", 60, 1
    for w in assets.HIDDEN:
        yield "new_objects", w, 12, 1
    for group, some in (("moves", MOVES), ("jobs", JOBS)):
        for cell, (case, _, n) in some.items():
            if case in can:
                yield group, cell, n, 1
    for cell, (case, _, n) in {**MOVES, **JOBS}.items():
        if case in can:
            yield "job_words", cell, ASKED_ANEW, 1
    for r in RELATIONS:
        yield "words", r or "pick", 10 * len(VARIANTS), len(VARIANTS)
    for lesson in (*lessons.SHARE, "turn"):
        yield "hard", lesson, 20, 2                                # 2n and 2n + 1 are the same table, see lessons.py
    for r in RELATIONS:
        yield "own_end", r or "pick", 10, 1
    yield "own_end", "jobs", 40, 1
    for n in skills.can(arm):
        yield "skills", n, 25, 1
    for n in skills.KEPT:
        yield "kept", n, 25, 1


def _seed(*what) -> int:
    """Far above every seed of a demo. Room for 1,000 tries."""
    return 10**12 + 1000 * zlib.crc32("|".join(map(str, what)).encode())


def paper(split: str = "val", arms=ALL_ARMS, groups=GROUPS, share: float = 1.0) -> list[Question]:
    """All questions, or with share the first ones of every cell. The arms get the same rooms and kinds of task."""
    out = []
    for arm in arms:
        for group, cell, n, together in _cells(arm):
            if group not in groups:
                continue
            units = max(1, round(share * n / together))
            for k in range(min(n, units * together)):
                unit, i = divmod(k, together)
                rooms = "train" if group == "known_rooms" or (group == "hard" and unit % 2) else split
                # the same scenes as in moves and jobs
                about = ("jobs" if cell in JOBS else "moves") if group == "job_words" else group
                seed = _seed(split, about, cell, unit) + (i if group == "hard" else 0)
                out.append(Question(f"{split}/{group}/{cell}/{k}/{arm}", group, cell, k, arm, rooms, seed, VARIANTS[i] if group == "words" else ""))
    return out


# ---------------------------------------------------------------- which words
@lru_cache(maxsize=1)
def trained() -> dict:
    """(object, place or None, relation) -> numbers of the arms (scripts/v3_trained.py)."""
    found = json.loads(Path(__file__).with_name("trained_v3.json").read_text(encoding="utf8"))
    return {(a, b or None, r): {ALL_ARMS[int(i)] for i in v} for (a, b, r), v in ((k.split("|"), v) for k, v in found.items())}


@lru_cache(maxsize=None)
def _known(arm: str):
    """What this arm was trained on: tasks per relation, all objects it moved, and the places per relation."""
    mine = sorted((k for k, arms in trained().items() if arm in arms), key=str)
    return {r: [k for k in mine if k[2] == r] for r in RELATIONS}, {k[0] for k in mine}, {r: sorted({k[1] for k in mine if k[2] == r}) for r in RELATIONS[1:]}


def shelf_of(w: str) -> str:
    return "hidden" if w in assets.HIDDEN else "old" if w in assets.KINDS else "new" if w in assets.NEW_KINDS else "work" if w in assets.WORK_KINDS else "library"


def kind_of(w: str):
    return {**assets.KINDS, **assets.NEW_KINDS, **assets.WORK_KINDS, **assets.LIB_KINDS}[w]


@lru_cache(maxsize=None)
def _has_test_model(w: str) -> bool:
    """Some kinds have too few models to keep one for tests; they can only be asked for in training rooms."""
    pool = assets.lib_items if w in assets.LIB_KINDS else assets.work_items if w in assets.WORK_KINDS else assets.new_items if w in assets.NEW_KINDS else assets.items
    return any(i.graspable for i in pool(w, "test"))


def _object(rng, words) -> str:
    """One of these objects: first the shelf, then the kind, so that rare kinds count as much as common ones."""
    by = {}
    for w in sorted(set(words)):
        by.setdefault(shelf_of(w), []).append(w)
    share = np.array([SHELVES[s] for s in by])
    return str(rng.choice(by[str(rng.choice(list(by), p=share / share.sum()))]))


def _allowed(a, b, relation) -> bool:
    return a != b and b not in assets.alike(a) and a not in assets.TOO_THIN and not (relation == "in" and not kind_of(a).small) and not (relation == "on" and a == "bowl")


def choose(q: Question, env: HouseEnv, rng) -> tuple:
    """(object, place or None, relation) for a question about a single task."""
    known, objects, goals = _known(q.arm)
    there = lru_cache(maxsize=None)(lambda w: bool(env.models(w)))
    can = lru_cache(maxsize=None)(lambda w: bool(env.models(w, True)))
    if q.group == "new_objects":
        options = [r for r in RELATIONS if r != "in" or kind_of(q.cell).small]
        relation = options[q.k % len(options)]
        return q.cell, (str(rng.choice([b for b in goals[relation] if there(b) and _allowed(q.cell, b, relation)])) if relation else None), relation
    kind, _, relation = q.cell.rpartition("/")
    relation = "" if relation == "pick" else relation
    if kind == "other arms":
        options = [t for t, arms in trained().items() if t[2] == relation and q.arm not in arms and t[0] in objects and t[1] in goals[relation]]
    elif kind == "never":
        from ita_policy.held_out import HELD_OUT                    # the ones that were left out on purpose, and for the rest any others
        options = [t for t in HELD_OUT if q.k % 4 == 0 and t[2] == relation and t[0] in objects and t[1] in goals[relation] and can(t[0]) and there(t[1])] or \
            [t for a in sorted(objects) for b in goals[relation] if (t := (a, b, relation)) not in trained() and _allowed(*t)]
    else:
        options = known[relation]
    options = [t for t in options if can(t[0]) and (not t[1] or there(t[1]))]
    if q.group == "known_rooms":                                    # mostly the kinds of new_rooms, to compare; every fifth is one that can only be asked here
        options = [t for t in options if _has_test_model(t[0]) == (q.k % 5 != 4)] or options
    a = _object(rng, [t[0] for t in options])
    mine = [t for t in options if t[0] == a]
    return tuple(mine[int(rng.integers(len(mine)))])


def room_for(q: Question, t: int, rng) -> int:
    """Houses and workplaces in turn, and every kind of them equally often. t: number of the try."""
    n = q.k // len(VARIANTS) if q.group == "words" else q.k
    if q.group == "new_objects":                                    # n % 4 is the relation
        n = n // 4 + assets.HIDDEN.index(q.cell) + n
    where = "places" if n % 2 else "houses"
    rooms = assets.list_rooms(q.split, where)
    if t >= 12:
        return int(rng.choice(rooms))
    kinds = sorted({r // 100 for r in rooms})
    first = RELATIONS.index(q.cell.rpartition("/")[2]) if q.cell.rpartition("/")[2] in RELATIONS else 0
    mine = [r for r in rooms if r // 100 == kinds[(n // 2 + 3 * first) % len(kinds)]]
    return mine[(n // 2 // len(kinds) + t) % len(mine)]


def misspell(text: str, rng) -> str:
    """One or two words with a typing mistake: letters swapped, one missing or one twice."""
    words = text.split()
    long = [i for i, w in enumerate(words) if len(w) >= 4]
    for i in rng.permutation(long)[:2]:
        w = words[i]
        while words[i] == w:
            j = int(rng.integers(1, len(w) - 1))
            words[i] = [w[:j] + w[j + 1] + w[j] + w[j + 2:], w[:j] + w[j + 1:], w[:j] + w[j] + w[j:]][int(rng.integers(3))]
    return " ".join(words)


def ask_anew(cell: str, case, rng) -> str:
    """A job in words that no demo has."""
    word = getattr(case, "word", "") or (case.part.word if getattr(case, "part", None) else case.target.word)
    several = lambda n, one, more: one if n == 1 else more  # noqa: E731
    many = cases.MANY.get(word, word + ("es" if word.endswith("x") else "s"))
    names = [f"one {p.word}" for p in getattr(case, "parts", ())]
    return str(rng.choice(SAY_JOB[cell])).format(**{
        "a": word, "as": many, "colour": getattr(case, "colour", ""), "text": names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else "",
        "tube": several(len(getattr(case, "tubes", ())), "sample tube", "sample tubes"), "box": several(len(getattr(case, "boxes", ())), "box", "boxes"),
        "part": several(len(getattr(case, "inside", ())), word, many)})


# ---------------------------------------------------------------- the scene of a question
def make_env(split: str) -> HouseEnv:
    return HouseEnv(EnvConfig(split=split, wide=True, stand=True, where="all"))


def turn_needed(env):
    """Degrees the hand must turn to hold the object across its narrow side, and if the object is long."""
    from ita_sim.expert import Expert
    p, c = env.task.target, env.ctrl.rot[:, env.kin.close_axis]
    turn = np.degrees(abs(Expert(env)._grasp(p)[1] - np.arctan2(c[1], c[0])))
    return round(float(turn)), bool(max(p.size[:2]) > 1.15 * min(p.size[:2]))


def begin(env: HouseEnv, q: Question, tries: int = 60):
    """Build the scene. Returns what the robot sees and the number of the try, or (None, tries) when there is no good scene.
    env: make_env(q.split)."""
    env.use(q.arm)
    env.cfg.many, env.cfg.hold_steps = q.group != "hard", 10**9 if q.group == "own_end" else 5
    images, env.cfg.images = env.cfg.images, False
    try:
        for t in range(tries):
            try:
                _build(env, q, q.seed + 2 * t, t)
            except SceneError:
                continue
            env.cfg.images = images
            return env.observe(), t
    finally:
        env.cfg.images = images
    return None, tries


def _build(env, q, seed, t):
    rng = np.random.default_rng([q.seed, t // 3, 1])                # the same words for three tries, so that hard ones stay in
    if q.group in ("moves", "jobs", "job_words") or q.cell == "jobs":
        can = [c for c in {**MOVES, **JOBS} if {**MOVES, **JOBS}[c][0] in cases.can(q.arm)]
        cell = can[(q.k * 7) % len(can)] if q.cell == "jobs" else q.cell
        name, form, _ = {**MOVES, **JOBS}[cell]
        env.go("places")
        env.reset_case(seed, name, tries=4, form=form)
        if q.group == "job_words":
            env.task.command = ask_anew(cell, env.task, np.random.default_rng([q.seed, 2]))
    elif q.group in EXTRA:
        env.go("places")
        env.reset_case(seed, q.cell, tries=4, form="kept" if q.group == "kept" else "")
    elif q.group == "hard":
        env.go("places" if q.k // 2 // 2 % 2 else "houses")
        lessons.begin(env, seed, lessons.plan(seed, env, q.cell), tries=6)
        if q.cell == "turn" and turn_needed(env)[0] < 30:
            raise SceneError("hardly a turn")
    elif q.group == "words":
        _one_scene_four_sentences(env, q, seed, t, rng)
    else:
        env.reset(seed, room=room_for(q, t, rng), words=choose(q, env, rng), tries=4)


def _one_scene_four_sentences(env, q, seed, t, rng):
    a, b, relation = words = choose(q, env, rng)
    others = [x for x, y, r in _known(q.arm)[0][relation] if x not in (a, b) and x not in assets.alike(a) | (assets.alike(b) if b else set()) and env.models(x, True) and (not b or _allowed(x, b, relation))]
    if not others:
        raise SceneError("no other object")
    c = _object(rng, others)
    env.reset(seed, room=room_for(q, t, rng), words=words, tries=4, extra=(c,), lift=(c,))
    say = np.random.default_rng([q.seed, 3])
    normal, anew = tasks.command(say, "place" if b else "pick", a, b, relation, True), str(say.choice(SAY[relation])).format(a=a, b=b)
    why = env.give_task((c, b, relation), command=normal.replace(f"the {a}", f"the {c}", 1))     # must be possible in all four, or the scenes differ
    if not why and q.variant != "other object":
        why = env.give_task(words, command={"normal": normal, "new wording": anew, "spelling": misspell(normal, say)}[q.variant])
    if why:
        raise SceneError(why)


# ---------------------------------------------------------------- how far it got
def progress(env) -> tuple[int, int, bool]:
    """Of a whole job: steps that are done, steps in all, and if something was done that must not be."""
    t, s = env.task, env.scene
    form, n = getattr(t, "mode", ""), t.name
    if n == "pack":
        start = len(t.inside)
        return max(0, sum(t.in_box(p) and t.loose(p) for p in t.placed if p is not t.dest) - start), 4 - start, False
    if n == "sort":
        return int(t.in_box(t.row[t.bad])), 1, any(t.in_box(p) for i, p in enumerate(t.row) if i != t.bad)
    if n == "feed":
        return sum(t.on_belt(p) and not s.touching(p) for p in t.inside), len(t.inside), False
    if n == "kit":
        cells = {t.cell_of(p) for p in t.parts if t.loose(p)} - {None}
        return len(cells), len(t.parts), any(t.cell_of(p) is not None for p in t.wrong)
    if n == "rack":
        return sum(t.in_rack(p) and t.loose(p) for p in t.tubes), len(t.tubes), False
    if n == "stack":
        top, at = s.z_range(t.dest)[1], s.centre(t.dest)[:2]
        return sum(bool(np.linalg.norm(s.centre(p)[:2] - at) < 0.12 and s.z_range(p)[0] > top - 0.012 and t.loose(p)) for p in t.boxes), len(t.boxes), False
    if n == "battery":
        return int(s.touching(t.old, t.dest) and t.loose(t.old)) + int(t.in_device(t.new) and t.loose(t.new)), 2, False
    if n == "machine" and form == "load":
        return int(t.in_nest(t.part)) + int(t.in_nest(t.part) and t.cover() > 0.95) + int(t.running), 3, False
    if n == "machine" and form == "unload":
        return int(t.cover() < 0.1) + int(s.touching(t.part, t.tray) and t.loose(t.part)), 2, False
    if n == "test" and form == "test":
        right, wrong = ("green", "red") if t.good else ("red", "green")
        return int(t.shown) + int(t.shown and t.in_bin(t.part, t.bins[right])), 2, t.in_bin(t.part, t.bins[wrong])
    if n == "test" and form == "sort":
        return int(t.done(s)), 1, t.in_bin(t.part, t.bins["red" if t.good else "green"])
    if n == "button":
        return int(t.colour in t.pressed), 1, any(c != t.colour for c in t.pressed)
    return int(t.done(s)), 1, False


def site(room: int) -> str:
    return places.place_name(room)
