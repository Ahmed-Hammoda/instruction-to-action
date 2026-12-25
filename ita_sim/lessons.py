"""Scenes for things the policy did badly, made on purpose. Every demo or test task of this kind has one of these lessons:

    swap      "put A next to B" and "put B next to A" on the same table
    twins     two objects that look alike are on the table, and one time each of them is meant
    crowded   at least three more objects than the task needs
    second    a second task on a table where a first one was already done
    lying     the wanted bottle or shaker lies on its side
    turn      only when asked for by name: mostly objects that must be held across their narrow side, and the teacher
              turns the hand above the object (Expert(above=True))

The seeds 2n and 2n + 1 belong together: for swap and twins they show the same table with the other sentence, so only
the words tell what to do. Salt and pepper shaker are never together, because nobody can see which is which.
"""
import numpy as np

from ita_sim import tasks
from ita_sim.assets import KINDS, SAME_LOOK
from ita_sim.env import HouseEnv, SceneError

SHARE = dict(swap=0.20, twins=0.26, crowded=0.18, second=0.20, lying=0.16)
ALIKE = [("cup", "mug"), ("apple", "tomato"), ("potato", "egg"), ("potato", "apple"),
         ("egg", "apple"), ("soap bottle", "pepper shaker"), ("soap bottle", "salt shaker"), ("cup", "bowl")]
LONG = {"sponge": 0.35, "potato": 0.30, "mug": 0.15, "soap bottle": 0.12}                # the others share the rest
CAN_LIE = ("soap bottle", "salt shaker", "pepper shaker")


def possible(a, b, relation, can_pick) -> bool:
    if a not in can_pick or (b and b in (a, SAME_LOOK.get(a))):
        return False
    if not b or relation == "next to":
        return bool(b) == bool(relation)
    return KINDS[b].holds == relation and (KINDS[a].small if relation == "in" else a != "bowl")


def _task(seed, env):
    rng = np.random.default_rng([seed, 1])
    while not possible(*(words := tasks.balanced_words(rng, env.words, env.can_pick)), env.can_pick):
        pass
    return words


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _places(relation, available, can_pick, *objects):
    """Places where all of these objects can go."""
    return [b for b in sorted(available) if b not in objects and all(possible(a, b, relation, can_pick) for a in objects)]


def plan(seed: int, env: HouseEnv, lesson: str = "") -> dict:
    """What seed is about: lesson, words of the task, and what else must be on the table."""
    rng, other = np.random.default_rng([seed // 2, 3]), seed % 2
    lesson = lesson or str(rng.choice(list(SHARE), p=list(SHARE.values())))
    have, can = env.words, env.can_pick
    p = dict(lesson=lesson, room=int(rng.choice(env.rooms)), extra=(), lift=(), lying=(), fill=None)
    alike = [x for x in ALIKE if set(x) <= have]
    if lesson == "swap":
        pairs = [x for x in alike if set(x) <= can]
        a, b = _pick(rng, pairs) if rng.random() < 0.5 else rng.choice(sorted(can), 2, replace=False)
        while SAME_LOOK.get(str(a)) == b:
            a, b = rng.choice(sorted(can), 2, replace=False)
        a, b = (str(a), str(b)) if rng.random() < 0.5 else (str(b), str(a))
        p.update(build=(a, b, "next to"), words=(b, a, "next to") if other else (a, b, "next to"), lift=(b,))
    elif lesson == "twins" and rng.random() < 0.7:                      # which object is wanted
        while True:
            a, c = _pick(rng, [x for x in alike if set(x) <= can])
            relation = str(rng.choice(["", "next to", "on", "in"], p=[0.25, 0.35, 0.25, 0.15]))
            places = _places(relation, have, can, a, c) if relation else [None]
            if places:
                break
        b = _pick(rng, places)
        p.update(build=(a, b, relation), words=(c if other else a, b, relation), extra=(c,), lift=(c,))
    elif lesson == "twins":                                             # which place is wanted
        b, c = _pick(rng, alike)
        a = _pick(rng, [x for x in sorted(can) if x not in (b, c) and SAME_LOOK.get(x) not in (b, c)])
        p.update(build=(a, b, "next to"), words=(a, c if other else b, "next to"), extra=(c,))
    elif lesson == "crowded":
        words = _task(seed, env)
        p.update(room=int(np.random.default_rng([seed, 4]).choice(env.rooms)), build=words, words=words, fill=(4, 6))
    elif lesson == "lying":
        r = np.random.default_rng([seed, 1])
        relation, a = str(r.choice(["", "next to", "on"], p=[0.4, 0.35, 0.25])), _pick(r, [w for w in CAN_LIE if w in can])
        words = a, (_pick(r, _places(relation, have, can, a)) if relation else None), relation
        p.update(room=int(np.random.default_rng([seed, 4]).choice(env.rooms)), build=words, words=words, lying=(a,))
    elif lesson == "turn":
        r, all_words = np.random.default_rng([seed, 1]), sorted(can)
        rest = (1 - sum(LONG.values())) / max(1, len(can - set(LONG)))
        share = np.array([LONG.get(w, rest) for w in all_words])
        while True:
            relation, a = str(r.choice(["", "next to", "on", "in"], p=[0.3, 0.3, 0.25, 0.15])), str(r.choice(all_words, p=share / share.sum()))
            places = _places(relation, have, can, a) if relation else [None]
            if places:
                break
        words = a, _pick(r, places), relation
        p.update(room=int(np.random.default_rng([seed, 4]).choice(env.rooms)), build=words, words=words)
    elif lesson == "second":
        r = np.random.default_rng([seed, 1])
        while True:                                                     # the first task always puts something somewhere
            a, b, relation = first = tasks.balanced_words(r, have, can)
            if relation and possible(*first, can):
                break
        kind, words = r.random(), None
        for _ in range(50):
            c = _pick(r, [w for w in sorted(have) if w not in (a, b) and SAME_LOOK.get(w) not in (a, b)])
            again = str(r.choice(["", "next to", "on", "in"], p=[0.35, 0.35, 0.15, 0.15]))
            words = (a, c if again else None, again) if kind < 0.45 else (c, b, relation) if kind < 0.7 else \
                (c, _pick(r, [a, b]) if again else None, again)         # the same object, the same place, or something else
            if possible(*words, can) and words != first:
                break
        else:
            words = (a, None, "")
        p.update(room=int(np.random.default_rng([seed, 4]).choice(env.rooms)), build=first, words=words,
                 extra=tuple(w for w in words[:2] if w and w not in (a, b)), lift=tuple(w for w in words[:1] if w not in (a, b)))
    else:
        raise ValueError(f"there is no lesson {lesson}")
    return p


def begin(env: HouseEnv, seed: int, p: dict, tries: int = 25) -> dict:
    """Build the scene of this plan and give its task. Returns what the robot sees; SceneError when it is not possible."""
    from ita_sim.expert import Expert
    pair = p["lesson"] in ("swap", "twins")
    images, env.cfg.images = env.cfg.images, False
    try:
        env.reset(seed // 2 * 2 if pair else seed, room=p["room"], words=tuple(p["build"]), tries=tries,
                  extra=p["extra"], lift=p["lift"], lying=p["lying"], fill=p["fill"], clear=True)
        if p["lesson"] == "second":
            done = Expert(env, 1.0, rng=np.random.default_rng([seed, 5])).run()
            if not done["success"] or done["hits"]:
                raise SceneError(f"seed {seed}: the first task went wrong, {done['why'] or 'touched something'}")
            env.go_home(np.random.default_rng([seed, 6]))
            if any(env.scene.tilt(x) > 12 and x.word not in tasks.ROUND for x in env.scene.placed):
                raise SceneError(f"seed {seed}: something fell over in the first task")
        if tuple(p["words"]) != tuple(p["build"]) or p["lesson"] == "second":
            why = env.give_task(tuple(p["words"]), np.random.default_rng([seed, 7]))
            if why:
                raise SceneError(f"seed {seed}: {why}")
    finally:
        env.cfg.images = images
    return env.observe()
