"""General skills: the same movement with any object and with places of any shape and size, not one fixture per job.

insert    put any object into a holder whose hole suits it: round, or long so that the object must be turned
peg       put any part with a hole on a peg
press     press the asked button on a panel of any size, with one to five buttons
turn      open or close a valve of any size
stand     an object lies on its side: stand it up

Every place is made anew from a number, so the policy cannot learn one of them by heart. Some kinds of objects are never
used for a skill in the demos (KEPT). They are in other demos, so a test with them shows if the skill itself was learned.
"""
import mujoco
import numpy as np

from ita_sim import assets, fixtures
from ita_sim.cases import RINGS, Button, Case, NoRoom, Valve, _any, _best_yaw, _both, _turned_like, put, stand_up, take
from ita_sim.parts import BRASS, BRIGHT, INK, PAPER, STEEL, circle, measure
from ita_sim.shapes import ALU, DARK, SOFT, WHITE, YELLOW

ALL = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)      # every workplace with a table
# In demos of other tasks, but never with these skills.
KEPT = dict(insert=("candle", "soda can", "salt shaker", "flashlight", "lighter", "thermos", "medicine box", "toy car", "golf ball", "compass"), peg=("tape roll",))
LOOKS = [(0.95, 0.75, 0.05), (0.20, 0.23, 0.27), (0.85, 0.35, 0.06), (0.20, 0.40, 0.62), WHITE, (0.55, 0.12, 0.10), (0.20, 0.45, 0.30), SOFT, (0.10, 0.28, 0.60), (0.75, 0.76, 0.78),
         (0.45, 0.15, 0.60), (0.05, 0.55, 0.60)]
SHADES = {"green": (0.05, 0.62, 0.20), "red": (0.85, 0.06, 0.05), "blue": (0.05, 0.25, 0.80), "yellow": (0.95, 0.75, 0.05), "white": (0.95, 0.95, 0.95), "black": (0.04, 0.04, 0.05),
          "orange": (0.98, 0.45, 0.04)}


# ---------------------------------------------------------------- how the places are made
def holder(p, rng, i):
    """A block with one hole. option: "x,y,depth,round" of the hole in tenths of a millimetre, before the scale of the arm."""
    a, b, deep, kind = p.option.split(",")
    a, b, deep = int(a) / 1e4, int(b) / 1e4, int(deep) / 1e4
    look, edge, floor = LOOKS[rng.integers(len(LOOKS))], rng.uniform(0.016, 0.035, 2), rng.uniform(0.004, 0.022)
    x, y, h, is_round = a + 2 * edge[0], b + 2 * edge[1], deep + floor, kind == "round"
    if is_round and rng.random() < 0.4:                                    # a round block
        x = y = max(x, y)
        outside = lambda t: x / 2
    else:
        outside = lambda t: min(x / 2 / max(abs(np.cos(t)), 1e-9), y / 2 / max(abs(np.sin(t)), 1e-9))
    inside = (lambda t: a / 2) if is_round else (lambda t: min(a / 2 / max(abs(np.cos(t)), 1e-9), b / 2 / max(abs(np.sin(t)), 1e-9)))
    corners = [np.arctan2(v * s, u * r) % (2 * np.pi) for r, s in ((x, y), (a, b)) for u in (-1, 1) for v in (-1, 1)]
    turn = np.sort(np.r_[np.linspace(0, 2 * np.pi, 48, endpoint=False), corners])
    ring = lambda f, z, more=0.0: np.array([[(f(t) + more) * np.cos(t), (f(t) + more) * np.sin(t), z] for t in turn])
    p.loft([ring(outside, 0), ring(outside, h - 0.002), ring(outside, h, -0.0015), ring(inside, h, 0.003), ring(inside, h - 0.004), ring(inside, floor)], look, shine=0.5)
    inner = tuple(0.45 * np.array(look))
    p.loft([ring(inside, floor + 0.0004, -0.0005), ring(inside, floor + 0.0008, -0.0005)], inner)
    p.feel_box((0, 0, floor / 2), (x, y, floor) if not (is_round and x == y) else (0.8 * x, 0.8 * y, floor))
    z = floor + deep / 2
    for s in (-1, 1):
        p.feel_box((s * (a / 2 + (x - a) / 4), 0, z), ((x - a) / 2, y if not (is_round and x == y) else 0.6 * y, deep))
        p.feel_box((0, s * (b / 2 + (y - b) / 4), z), (a, (y - b) / 2, deep))
    if is_round:
        for k in (1, 3, 5, 7):
            t, r = k * np.pi / 4, a / 2 + 0.005
            p.feel_box((r * np.cos(t), r * np.sin(t), z), (0.010, 0.42 * a, deep), quat=[np.cos(t / 2), 0, 0, np.sin(t / 2)])
    p.at = (0.0, 0.0, h)


def peg(p, rng, i):
    """An upright peg on a foot of any shape."""
    look, r, h, thick = LOOKS[rng.integers(len(LOOKS))], rng.uniform(0.0065, 0.0088), rng.uniform(0.038, 0.075), rng.uniform(0.008, 0.030)
    wide = rng.uniform(0.09, 0.15, 2)
    if rng.random() < 0.5:
        p.round_box((0, 0, thick / 2), (*wide, thick), 0.010, look, edge=0.002)
        p.feel_box((0, 0, thick / 2), (*wide, thick))
    else:
        p.lathe([(wide[0] / 2, 0), (wide[0] / 2, thick - 0.002), (wide[0] / 2 - 0.002, thick)], look)
        p.feel_round(wide[0] / 2, 0, thick)
    metal, top = [BRIGHT, STEEL, BRASS, DARK][rng.integers(4)], thick + h
    p.lathe([(r, thick), (r, top - 0.010), (0.35 * r, top)], metal, shine=0.9)
    p.feel_round(r, thick, top - 0.010)
    p.feel_hull(np.r_[circle(r, top - 0.010, 12), circle(0.35 * r, top, 12)])
    p.foot, p.top = thick, top


def panel(p, rng, i):
    """A control box with one to five round buttons in a row or in two rows."""
    n = int(rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.2, 0.26, 0.26, 0.16]))
    names, look = [str(c) for c in rng.permutation(list(SHADES))[:n]], LOOKS[rng.integers(len(LOOKS))]
    r, h, rows = rng.uniform(0.012, 0.021), rng.uniform(0.025, 0.090), 2 if n >= 4 and rng.random() < 0.6 else 1
    gap = max(2 * r + 0.014, rng.uniform(0.050, 0.068))
    per = int(np.ceil(n / rows))
    x, y = max(per * gap + 0.030, 0.09), max(rows * gap + 0.030, 0.085)
    p.round_box((0, 0, h / 2), (x, y, h), 0.010, look, edge=0.003)
    p.feel_box((0, 0, h / 2), (x, y, h))
    rim, high = rng.random() < 0.6, rng.uniform(0.012, 0.020)
    p.buttons, p.high = {}, high + 0.0005
    for k, c in enumerate(names):
        row, col = divmod(k, per)
        many = min(per, n - row * per)
        u, v = (col - (many - 1) / 2) * gap, (row - (rows - 1) / 2) * gap
        if rim:
            p.lathe([(r + 0.005, h), (r + 0.005, h + 0.004), (r + 0.0015, h + 0.005)], ALU, pos=(u, v, 0), shine=0.8)
        b = p.on_moving(f"button_{c}", (u, v, h), mujoco.mjtJoint.mjJNT_SLIDE, (0, 0, -1), (0, 0.008), stiffness=600, damping=8, springref=-0.004)
        paint = b.paint(SHADES[c], glow=0.05)
        p.buttons[c] = paint
        b.lathe([(r, -0.004), (r, high - 0.003), (0.88 * r, high - 0.0005), (0.45 * r, high)], paint)
        b.feel_round(r, 0.0, high)
        if rows == 1 and rng.random() < 0.7:
            p.box((u, y / 2 - 0.012, h + 0.0008), (0.030, 0.010, 0.0012), PAPER)
            p.box((u, y / 2 - 0.012, h + 0.0016), (0.018, 0.003, 0.0006), INK)


def lever(p, rng, i):
    """A valve like fixtures.pipe_valve, of any height, with a lever of any length."""
    z, long, paint = rng.uniform(0.045, 0.100), rng.uniform(0.085, 0.130), list(SHADES.values())[rng.integers(4)]
    metal, pipe, half, r = [BRASS, BRIGHT, STEEL][rng.integers(3)], [(0.72, 0.74, 0.77), (0.80, 0.45, 0.25), (0.10, 0.30, 0.55), (0.60, 0.62, 0.64)][rng.integers(4)], rng.uniform(0.09, 0.13), rng.uniform(0.010, 0.016)
    foot = (2 * half + 0.01, rng.uniform(0.09, 0.13), 0.012)
    p.round_box((0, 0, 0.006), foot, 0.012, LOOKS[rng.integers(len(LOOKS))], edge=0.002)
    p.feel_box((0, 0, 0.006), foot)
    lie = [0.5 ** 0.5, 0, 0.5 ** 0.5, 0]
    p.rod((-half, 0, z), (half, 0, z), r, pipe, shine=0.7)
    p._solid(mujoco.mjtGeom.mjGEOM_CYLINDER, [r, half, 0], [0, 0, z], lie)
    for s in (-1, 1):
        p.box((s * 0.75 * half, 0, (z + 0.006) / 2), (0.016, 0.030, z - 0.006), STEEL)
        p.feel_box((s * 0.75 * half, 0, z / 2), (0.016, 0.034, z))
    p.lathe([(r + 0.004, -0.028), (r + 0.009, -0.014), (r + 0.010, 0), (r + 0.009, 0.014), (r + 0.004, 0.028)], metal, pos=(0, 0, z), quat=lie, shine=0.7)
    p.feel_box((0, 0, z), (0.050, 0.036, 0.036))
    top = z + r + 0.022
    p.lathe([(0.009, z), (0.009, top)], metal)
    p.feel_round(0.009, z + 0.02, top)
    q = p.on_moving("lever", (0, 0, top), mujoco.mjtJoint.mjJNT_HINGE, (0, 0, 1), (fixtures.OPEN, fixtures.CLOSED), damping=0.05, frictionloss=0.12)
    q.round_box((long / 2 - 0.012, 0, 0.004), (long, 0.018, 0.007), 0.008, paint, edge=0.0015)
    q.lathe([(0.0075, 0.006), (0.0075, 0.013), (0.005, 0.0145)], BRIGHT, n=6)
    q.feel_box((long / 2 - 0.012, 0, 0.004), (long, 0.020, 0.011))
    p.grab_at, p.lever_at = long - 0.031, top + 0.003


MAKE = {"holder": holder, "peg": peg, "panel": panel, "lever": lever}


# ---------------------------------------------------------------- the skills
class Skill(Case):
    kinds = ALL

    def made(self, word, option=""):
        """A place that nobody has seen before. Test rooms never get one of the demos."""
        i = int(self.rng.integers(10 ** 8)) * 2 + (self.split != "train")
        lo, hi = measure(word, i, option)
        return assets.Item(word, f"{word}_{i}", f"made/{word}/{i}/{option}", tuple(lo.round(5).tolist()), tuple(hi.round(5).tolist()), self.split, 1.0)

    def place_on(self, spot, item, edge=0.012, **more):
        from ita_sim.scene import Placed
        p = Placed(item, np.zeros(2), float(self.rng.uniform(-np.pi, np.pi)), self.k, fixed=True)
        p.room = p.radius + edge
        p.xy = self.free(spot, p.room, **more)
        self.placed.append(p)
        return p

    def thing(self, spot, word, test, lying=False, **more):
        """An object of this kind that passes the test."""
        from ita_sim.scene import Placed
        pool = [i for i in self.env.models(word, True) if test(i)]
        if not pool:
            raise NoRoom(f"no {word} for this")
        p = Placed(pool[self.rng.integers(len(pool))], np.zeros(2), float(self.rng.uniform(-np.pi, np.pi)), float(self.rng.uniform(0.94, 1.0)) * self.k, lying)
        p.xy = self.free(spot, p.radius + 0.025, gap=0.05, **more)
        return p

    def others(self, spot, most=2):
        """Things that are only there."""
        from ita_sim.scene import Placed
        here = {p.word for p in self.placed}
        near = set().union(*(assets.alike(w) for w in here))
        pool = [w for w in things() if w not in here | near | set(assets.HIDDEN)]
        for w in self.rng.permutation(pool)[:int(self.rng.integers(0, most + 1))]:
            models = self.env.models(str(w), True)
            if not models:
                continue
            p = Placed(models[self.rng.integers(len(models))], np.zeros(2), float(self.rng.uniform(-np.pi, np.pi)), self.k)
            try:
                p.xy = self.free(spot, p.radius + 0.01, gap=0.05)
            except NoRoom:
                continue
            self.placed.append(p)

    def word(self, skill, pool):
        """form "kept": one of the kinds that no demo has with this skill."""
        kept = KEPT.get(skill, ())
        pool = [w for w in pool if (w in kept) == (self.form == "kept")]
        return str(self.rng.choice(pool))


def things() -> list[str]:
    """Every kind that can be picked up."""
    return [w for w, k in assets.ALL_KINDS.items() if k.grasp == "body" and w not in assets.TOO_THIN and w not in assets.FIXTURES and w not in assets.HIDDEN]


def _low_hold(i):
    """The lowest height above its underside at which the fingers hold it."""
    if i.hold:
        return min(z for _, _, z, *_ in i.hold[:3]) * i.scale - i.lo[2] * i.scale
    kind = assets.ALL_KINDS[i.word]
    return max(i.size[2] - kind.grab, kind.floor)


class Insert(Skill):
    """A tall object goes deep into a tight hole, a flat one into a wide and shallow place where the fingers fit too."""
    name, limit = "insert", 500

    def build(self, spot, place):
        for _ in range(12):
            w = self.word("insert", things())
            try:
                a = self.thing(spot, w, lambda i: max(i.size[:2]) < 0.105)
                break
            except NoRoom:
                continue
        else:
            raise NoRoom("nothing to put in")
        k, (sx, sy, sz) = a.stretch / self.k, a.item.size
        self.free_z = _low_hold(a.item) * k                                # so much of it stays above the hole, before the scale of the arm
        self.tall = self.free_z > 0.030
        oblong = max(sx, sy) > 1.15 * min(sx, sy) or a.word in ("metal block", "cardboard box", "medicine box", "tissue box", "brick")
        if self.tall:
            deep, spare = float(self.rng.uniform(0.014, min(0.032, self.free_z - 0.014))), float(self.rng.uniform(0.004, 0.009))
        else:                                                              # the open fingers must fit in beside it
            deep, spare = float(self.rng.uniform(0.006, 0.011)), float(self.rng.uniform(0.012, 0.018))
        if oblong:
            x, y, kind = sx * k + 2 * spare, sy * k + 2 * spare, "long"
        else:
            x = y = max(sx, sy) * k + 2 * spare
            kind = "round"
        self.oblong, self.spare, self.deep = oblong, spare, deep
        self.dest = self.place_on(spot, self.made("holder", f"{round(1e4 * x)},{round(1e4 * y)},{round(1e4 * deep)},{kind}"), near=self.env.kind.near + 0.03)
        a.xy = self.free(spot, a.radius + 0.025, gap=0.05)
        a.lying = bool(self.tall and not a.item.hold and not oblong and self.rng.random() < 0.15 and not self.env.kind.on_table)
        self.target = a
        self.placed.append(a)
        self.others(spot)
        self.must_see = [a, self.dest]
        n = a.word
        self.say(f"put the {n} in the holder", f"put the {n} into the holder", f"insert the {n} into the holder", f"place the {n} in the holder", f"put the {n} in the hole", f"push the {n} into the hole",
                 f"insert the {n} into the hole", f"the {n} goes in the holder", f"pick up the {n} and put it in the holder", f"fit the {n} into the hole")

    def begin(self, scene):
        super().begin(scene)
        self.mouth = self.at(self.dest, self.plan_of(self.dest).at)

    def points(self):
        s, h = self.scene, self.free_z * self.k
        return [([self.mouth + [0, 0, 0.10 + h], self.mouth + [0, 0, max(h - self.deep * self.k, 0.012)]], _any(self)), ([s.centre(self.target)], _any(self))]

    def done(self, scene):
        p = self.target
        v = scene.rotation(self.dest).T @ (scene.centre(p) - self.mouth)
        near = 1.3 * self.spare * self.k + 0.003
        return bool(np.hypot(*v[:2]) < near and scene.z_range(p)[0] < self.mouth[2] - 0.55 * self.deep * self.k and scene.tilt(p) < 18 and self.loose(p))

    def teach(self, ex):
        p, s = self.target, self.scene
        yield from stand_up(ex, p)
        z = None
        if self.tall and not p.item.hold:                                  # so high that the fingers stay out of the hole
            z = max(s.z_range(p)[1] - p.kind.grab, s.z_range(p)[0] + self.deep * self.k + 0.014)
        yield from take(ex, p, z)

        def turned():
            if not self.oblong:
                hang = max(_hang(ex, p), 0.02)
                return ex.env.kin.top_down(_best_yaw(ex, [self.mouth + [0, 0, 0.09 + hang], self.mouth + [0, 0, hang - self.deep * self.k]], _any(ex)))
            along = self.dest.yaw + (0.0 if p.size[0] >= p.size[1] else np.pi / 2)
            return ex.env.kin.top_down(_best_yaw(ex, [self.mouth + [0, 0, 0.10], self.mouth + [0, 0, 0.03]], _turned_like(ex, p, along)))
        yield from put(ex, p, self.mouth[:2], self.mouth[2] - (self.deep - 0.003) * self.k, turned, exact=0.022 if self.tall else 0.014)
        yield from ex._wait(False, 10)


def _hang(ex, p):
    """How far the hand is above the underside of what it holds."""
    s = ex.env.scene
    return (s.spot.base + s.R_base @ ex.env.ctrl.pos)[2] - s.z_range(p)[0]


class Peg(Skill):
    name, limit = "peg", 450

    def build(self, spot, place):
        a = self.word("peg", RINGS)
        self.dest = self.place_on(spot, self.made("peg"), near=self.env.kind.near + 0.03)
        self.target = self.item(a, (0, 0), self.rng.uniform(-np.pi, np.pi), "ring")
        self.placed.pop()
        self.target.xy = self.free(spot, self.target.radius + 0.025, gap=0.04)
        self.placed.append(self.target)
        self.others(spot)
        self.must_see = [self.target, self.dest]
        self.say(f"put the {a} on the peg", f"put the {a} on the post", f"slide the {a} onto the peg", f"place the {a} on the peg", f"hang the {a} on the peg", f"pick up the {a} and put it on the peg", f"the {a} goes on the peg")

    def begin(self, scene):
        super().begin(scene)
        plan = self.plan_of(self.dest)
        self.foot, self.top = self.at(self.dest, (0, 0, plan.foot)), self.at(self.dest, (0, 0, plan.top))

    def points(self):
        return [([self.top + [0, 0, 0.07], self.top], _any(self)), ([self.scene.centre(self.target)], _any(self))]

    def done(self, scene):
        p = self.target
        return bool(np.linalg.norm(scene.centre(p)[:2] - self.foot[:2]) < 0.013 and scene.z_range(p)[0] < self.foot[2] + 0.012 and scene.tilt(p) < 10 and self.loose(p))

    def teach(self, ex):
        yield from take(ex, self.target)
        yield from put(ex, self.target, self.top[:2], max(self.top[2] - 0.022 * self.k, self.foot[2] + 0.004), up=0.09 * self.k, exact=0.025)
        yield from ex._wait(False, 10)


class Press(Skill, Button):
    name, limit = "press", 300

    def build(self, spot, place):
        self.dest = self.target = self.place_on(spot, self.made("panel"), edge=0.03)
        plan = self.plan_of(self.dest)
        self.colours, self.high = list(plan.buttons), plan.high
        self.colour = str(self.rng.choice(self.colours))
        self.others(spot, 1)
        self.must_see = [self.dest]
        c = self.colour
        one = ("press the button", "push the button", "hit the button") if len(self.colours) == 1 and self.rng.random() < 0.5 else ()
        self.say(*(one or (f"press the {c} button", f"push the {c} button", f"hit the {c} button", f"press the {c} one", f"press {c}", f"use the {c} button", f"push {c}")))


class Turn(Skill, Valve):
    name = "turn"

    def build(self, spot, place):
        self.dest = self.target = self.place_on(spot, self.made("lever"), edge=0.045, far=min(self.env.kind.far, 0.60))
        plan = self.plan_of(self.dest)
        self.r, self.high = plan.grab_at, plan.lever_at
        self.shut = self.form == "close" if self.form in ("open", "close") else bool(self.rng.random() < 0.5)
        self.others(spot, 1)
        self.must_see = [self.dest]
        self.say(*(("close the valve", "turn off the valve", "shut the valve", "turn the valve off", "close the pipe valve", "turn the lever to close the valve") if self.shut else
                   ("open the valve", "turn on the valve", "turn the valve on", "open the pipe valve", "open up the valve", "turn the lever to open the valve")))


class Stand(Skill):
    """What lies on its side stands again."""
    name, limit = "stand", 350

    def build(self, spot, place):
        for _ in range(12):
            w = self.word("stand", things())
            try:
                a = self.thing(spot, w, lambda i: not i.hold and i.size[2] > 1.6 * max(i.size[:2]) and max(i.size[:2]) < 1.15 * min(i.size[:2]) and 0.055 < i.size[2] < 0.2, lying=True)
                break
            except NoRoom:
                continue
        else:
            raise NoRoom("nothing to stand up")
        self.target = a
        self.placed.append(a)
        self.others(spot)
        self.must_see = [a]
        n = a.word
        self.say(f"stand the {n} up", f"stand up the {n}", f"put the {n} upright", f"the {n} fell over, stand it up", f"set the {n} upright", f"make the {n} stand")

    def points(self):
        return [([self.scene.centre(self.target)], _any(self))]

    def done(self, scene):
        p = self.target
        return bool(scene.tilt(p) < 8 and self.loose(p) and abs(scene.z_range(p)[0] - scene.spot.height) < 0.012)

    def teach(self, ex):
        yield from stand_up(ex, self.target)
        yield from ex._wait(False, 10)


SKILLS = {c.name: c for c in (Insert, Peg, Press, Turn, Stand)}
NOT_FOR = {"so101": ("stand",), "iiwa": ("stand",)}      # these hands cannot lean far enough to both sides


def can(arm: str) -> list[str]:
    return [n for n in SKILLS if n not in NOT_FOR.get(arm, ())]
