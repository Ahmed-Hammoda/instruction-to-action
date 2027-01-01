"""Real cases: work that takes more than one pick and place, or that moves something that is not picked up.

pack      equal parts come on a moving belt; fill the box beside the arm (four parts are a full box)
sort      the same line, but one part is rusty; take it out and put it into the red box
fit       put a part with a hole on an upright pin
battery   take the old battery out of a device, put it on the tray, and put the new one in
valve     turn the lever of a valve until it is closed or open
button    press the button of the asked colour on a control panel
toolbox   close the lid of a toolbox
machine   put a part into a small machine, close its cover, press start; or the way back; or one of these steps
test      put a part into the tester, press the button, and put it into the green or the red box, as the lamp says
kit       put the named parts into a tray with four places
rack      put sample tubes into a rack
stack     stack boxes on a pallet
feed      put parts from a box on the moving belt

A Case stands in for a Task (tasks.py): it has a command, a target, a goal that can be checked, and here also a teacher.
"""
import mujoco
import numpy as np

from ita_sim import assets, fixtures, parts, places, tasks
from ita_sim.arms import JAW
from ita_sim.robot import CONTROL_DT, MAX_MOVE, MAX_TURN, rotmat, rotvec
from ita_sim.rooms import Spot
from ita_sim.scene import Placed, rot_z

LAG = 0.12                                         # seconds that the real hand is about behind its command
MANY = {"battery": "batteries", "hex nut": "hex nuts"}
ON_LINE = ("gear", "hex nut", "bolt", "bearing", "battery", "shaft", "tape roll", "pill bottle", "sample tube", "medicine box", "metal block")
RUSTY = ("gear", "hex nut", "bolt", "bearing", "shaft", "metal block")
RINGS = ("bearing", "hex nut", "gear", "tape roll")
ROUND = ("gear", "bolt", "bearing", "battery", "shaft", "tape roll", "pill bottle", "sample tube")


ROUND_THINGS = tasks.ROUND


class NoRoom(Exception):
    """This place has no room for the case; another try may find some."""


class Case:
    name, line, limit = "", False, 450             # limit: most steps of 66 ms
    kinds = ()                                     # kinds of places with a table for it
    skill, relation = "case", ""
    form = ""                                      # which form of the case is wanted (tests); "" takes one by chance
    way = 0                                        # so that a case can be asked like a teacher, see _best_yaw

    def __init__(self, env, rng):
        self.env, self.rng, self.k, self.split = env, rng, env.kind.shrink, env.object_split
        self.target = self.dest = None
        self.placed, self.command = [], ""
        self.belt = None

    # ------------------------------------------------------------ building
    def item(self, word, xy, yaw=0.0, option="", number=None, **more):
        """An object of parts.py or fixtures.py."""
        pool = [i for i in assets.work_items(word, self.split, option) if i.size[2] * self.k <= max(self.env.kind.tall, 0.1) or word in assets.FIXTURES]
        if not pool:
            raise NoRoom(f"{word} is too tall")
        p = Placed(pool[self.rng.integers(len(pool)) if number is None else number % len(pool)], np.array(xy, float), float(yaw), self.k, **more)
        self.placed.append(p)
        return p

    def say(self, *texts):
        self.command = str(self.rng.choice(texts))

    def free(self, spot, radius, near=None, far=None, gap=0.03):
        """A random free point of the surface."""
        kind, r = self.env.kind, np.linalg.norm(spot.cells - spot.base[:2], axis=1)
        ok = (spot.margin > radius) & (r > (near or kind.near)) & (r < (far or min(kind.far - 0.02, 0.63)))
        for p in self.placed:
            ok &= np.linalg.norm(spot.cells - p.xy, axis=1) > radius + getattr(p, "room", p.radius) + gap
        if not ok.any():
            raise NoRoom("no free place")
        return spot.cells[self.rng.choice(np.flatnonzero(ok))] + self.rng.uniform(-0.01, 0.01, 2)

    def stand_on(self, spot, word, room, **more):
        """A fixture on the table. room: radius that it needs."""
        p = self.item(word, (0, 0), self.rng.uniform(-np.pi, np.pi), fixed=True)
        self.placed.pop()
        room *= self.k
        p.xy = self.free(spot, room, **more)
        p.room = room
        self.placed.append(p)
        return p

    # ------------------------------------------------------------ while it runs
    def begin(self, scene):
        self.scene = scene
        self.allowed = {p.body for p in self.placed}

    def update(self, scene):
        """Before every step."""

    def loose(self, p):
        """Lies still and is not held."""
        s = self.scene
        return not s.touching(p) and np.linalg.norm(s.d.cvel[p.body][3:]) < 0.05

    def at(self, p, local):
        """A point of a fixture (z up, metres, before scaling) in the world."""
        s = self.scene
        return s.d.xpos[p.body] + s.rotation(p) @ (np.asarray(local, float) * p.stretch)

    def joint(self, p, name):
        return self.scene.m.joint(f"obj{self.placed.index(p)}/{name}")

    def points(self):
        """What the hand must be able to reach, as lists of points of the world with the turns that would do."""
        return []

    def reachable(self) -> bool:
        return all(_reach(self, goals, yaws)[0] < 0.006 for goals, yaws in self.points())

    def plan_of(self, p):
        """What the maker of this fixture wrote down about it."""
        _, word, number, option = p.item.path.split("/")
        return parts.make(word, int(number), option)


# ---------------------------------------------------------------- moves of the teacher
def _to(ex, goal, rot, grip, speed=1.0, rise=1.0):
    """One action towards a point of the world that may move."""
    c = ex.env.ctrl
    v = (ex.env.scene.to_base(goal) - c.pos) / MAX_MOVE
    v[2] = np.clip(v[2], -rise, rise)
    v /= max(1.0, np.linalg.norm(v) / speed)
    return np.r_[v, np.clip(rotvec(rot @ c.rot.T) / MAX_TURN, -0.6, 0.6), 1.0 if grip else -1.0]


def _hand(ex):
    s = ex.env.scene
    return s.spot.base + s.R_base @ ex.env.arm.state().pos


def _set_hand(ex):
    s = ex.env.scene
    return s.spot.base + s.R_base @ ex.env.ctrl.pos


def _yaw_along(ex, world):
    """The turn with which the fingers close along this direction of the world, the nearer one of two."""
    c = ex.env.ctrl.rot[:, ex.env.kin.close_axis]
    now, y = np.arctan2(c[1], c[0]), world - ex.env.scene.spot.yaw
    return now + (y - now + np.pi / 2) % np.pi - np.pi / 2


def _reach(ex, goals, yaws):
    """(how much is missing, turn): the first of these turns with which the arm gets to all points of the world, one after another."""
    kin, best = ex.env.kin, (np.inf, yaws[0])
    for y in yaws:
        q, rot, worst = ex.env.ctrl.q.copy(), kin.top_down(y), 0.0
        for goal in np.atleast_2d(goals):
            goal = ex.env.scene.to_base(goal)
            for _ in range(60):
                pos, now = kin.fk(q)
                e, w = goal - pos, rotvec(rot @ now.T)
                left = np.linalg.norm(e) + 0.1 * np.linalg.norm(w)
                if left < 0.003:
                    break
                q = kin.ik(q, pos + e * min(1, MAX_MOVE / max(np.linalg.norm(e), 1e-9)), rotmat(w * min(1, 0.6 * MAX_TURN / max(np.linalg.norm(w), 1e-9))) @ now)
            worst = max(worst, left)
            if worst > 0.05:
                break
        if worst < 0.003:
            return worst, y
        best = min(best, (worst, y))
    return best


def _best_yaw(ex, goals, yaws):
    """The first turn that works. ex.way: another try begins with another one."""
    k = ex.way % len(yaws)
    return _reach(ex, goals, list(yaws[k:]) + list(yaws[:k]))[1]


def _any(ex, *first):
    """Turns to try when the direction of the fingers does not matter: the present one, then others."""
    c = ex.env.ctrl.rot[:, ex.env.kin.close_axis]
    now = np.arctan2(c[1], c[0])
    return [now + a for a in np.radians([0, 40, -40, 80, -80, 120, -120, 180])]


def _both(yaw, spread=0.0):
    """The same direction of the fingers in all turns that a wrist may have; spread: these angles beside it are fine too."""
    return [yaw + a + k * np.pi for a in ((0.0, spread, -spread) if spread else (0.0,)) for k in (0, 1, -1)]


def _go(ex, goal, rot, grip, speed=1.0, limit=90):
    yield from ex._go(ex.env.scene.to_base(goal), rot, grip, speed, limit)


def _sink(ex, p, goal_xy, rot, low):
    """Bring the held object, not the hand, exactly over a point, and then down until its bottom is at height low."""
    s, good = ex.env.scene, 0
    for _ in range(30):
        off = goal_xy - s.centre(p)[:2]
        good = good + 1 if np.linalg.norm(off) < 0.0012 else 0
        if good >= 2:
            break
        yield _to(ex, _set_hand(ex) + [*(0.5 * off), 0], rot, True, 0.4)
    for _ in range(40):
        left = s.z_range(p)[0] - low
        if left < 0.001:
            break
        yield _to(ex, _set_hand(ex) + [*(0.5 * (goal_xy - s.centre(p)[:2])), -min(left, 0.005)], rot, True, 0.4)


def _tip(ex, yaw):
    """From the tip of the closed fingers to the point of the hand. Not zero when only one finger moves."""
    if not ex.env.kind.one_jaw:
        return np.zeros(3)
    return ex.env.scene.R_base @ np.array([np.cos(yaw), np.sin(yaw), 0]) * (JAW / 2 - 0.008)


# ---------------------------------------------------------------- on the line
class Line(Case):
    line, dest_word = True, "box"
    SLOTS = [(-1, 1), (1, 1), (-1, -1), (1, -1)]

    def words(self):
        return ON_LINE

    def build(self, spot, place):
        rng, k, b = self.rng, self.k, place.belt
        self.belt, self.box_at = b, np.array(place.box)
        self.turned = 0.0
        self.word = str(rng.choice(self.words()))
        word, number = self.word, int(rng.integers(100))
        size = self.item(word, (0, 0), number=number).size
        self.placed.clear()
        wide = max(0.17 * k, size[:2].max() + 0.085 * k) * rng.uniform(1.0, 1.35)
        n = max(5, int(2 * b["turn"] / wide))
        self.gap, first = 2 * b["turn"] / n, rng.uniform(0, 1)
        self.fast = float(rng.uniform(0.05, 0.12)) * (1 if b["k"] == 1 else 0.4)
        self.stops = bool(rng.random() < 0.35)                              # a belt that waits when a part is in front of the arm
        self.bad = -1
        at = -b["turn"] + (np.arange(n) + first) * self.gap
        self.choose_bad(at, n)
        turn = 0.0 if word in ROUND else np.pi / 2 * rng.integers(2)
        self.row = []
        for i, x in enumerate(at):
            yaw = rng.uniform(-np.pi, np.pi) if word in ROUND else turn + rng.uniform(-0.15, 0.15)
            self.row.append(self.item(word, (x, b["y"] + rng.uniform(-0.02, 0.02) * k), yaw, "rusty" if i == self.bad else "", number, z=b["top"]))
        self.dest = self.item(self.dest_word, self.box_at[:2], self.turned, fixed=True, z=self.box_at[2])
        self.inside = []
        for i in rng.permutation(4)[:self.already()]:
            self.inside.append(self.item(word, self.slot(i), self.turned + (np.pi / 2 if size[0] > 1.15 * size[1] else 0.0), self.kind_inside, number, z=self.box_at[2] + 0.006 * k))
        front = np.argmin(np.abs(at))
        self.target = self.row[self.bad if self.bad >= 0 else front]
        self.must_see = [self.row[front], self.dest]

    kind_inside = ""

    def choose_bad(self, at, n):
        pass

    def slot(self, i):
        a, b = self.SLOTS[i]
        c, s = np.cos(self.turned), np.sin(self.turned)
        x, y = a * 0.078 * self.k, b * 0.058 * self.k
        return self.box_at[:2] + [c * x - s * y, s * x + c * y]

    def in_box(self, p):
        s = self.scene
        c = s.centre(p)
        x, y = c[:2] - self.box_at[:2]
        c1, s1 = np.cos(self.turned), np.sin(self.turned)
        u, v = c1 * x + s1 * y, -s1 * x + c1 * y
        return abs(u) < fixtures.BOX[0] / 2 * self.k and abs(v) < fixtures.BOX[1] / 2 * self.k and s.z_range(p)[0] < self.box_at[2] + 0.06 * self.k

    def on_belt(self, p):
        c, b = self.scene.centre(p), self.belt
        return abs(c[1] - b["y"]) < b["wide"] / 2 + 0.02 and self.scene.z_range(p)[0] < b["top"] + 0.012

    def update(self, scene):
        """The belt starts slowly; what has gone through the tunnel at the end comes out of the other one again."""
        near = 0.03 * max(self.belt["k"], 0.6)
        wait = self.stops and any(abs(scene.centre(p)[0]) < near and self.on_belt(p) for p in self.wanted())
        scene.speed += np.clip((0.0 if wait else self.fast) - scene.speed, -0.02, 0.02)
        for p in self.row:
            if scene.d.xpos[p.body][0] > self.belt["turn"] and self.on_belt(p):
                scene.d.qpos[p.qadr] -= 2 * self.belt["turn"]

    # ---- teacher
    def next_one(self):
        """The part that will be in front of the arm when the hand gets there."""
        s, k, best = self.scene, self.belt["k"], None
        for p in self.wanted():
            x = s.centre(p)[0]
            then = x + self.fast * 1.8
            if self.stops and x < 0.03:
                then = min(then, 0.03)
            if self.on_belt(p) and s.tilt(p) < 12 and -0.30 * k < then < 0.16 * k and (best is None or x > best[0]):
                best = (x, p)
        return best and best[1]

    def fetch(self, ex, tries=3):
        """The next part from the belt; when it slips, wait for the next one (or follow the same)."""
        for k in range(tries):
            begin = ex.env.steps
            got = yield from self._fetch(ex)
            if got:
                return got
            ex.forget(begin)
            hand = _set_hand(ex)
            yield from _go(ex, hand + [0, 0, 0.02], ex.env.ctrl.rot.copy(), False, 0.8)
        raise ex.stuck("object slipped")

    def points(self):
        k, b, high = self.belt["k"], self.belt, self.box_at[2] + fixtures.BOX[2] * self.k + 0.08 * self.k
        along = _both(_yaw_along(self, 0.0))
        near = 0.5 if self.env.kind.on_table else 1.0
        return [([[x * k, b["y"], b["top"] + 0.03]], along) for x in (-0.25, 0.18)] + \
               [([[*(near * self.slot(i) + (1 - near) * self.box_at[:2]), high]], _any(self)) for i in range(4)]

    def _fetch(self, ex):
        """Wait for the next part, follow it, and take it from the moving belt. Returns nothing when it slips."""
        s, k = self.scene, self.belt["k"]
        along = ex.env.kin.top_down(_yaw_along(ex, 0.0))
        for _ in range(420):
            p = self.next_one()
            if p is not None:
                break
            tall = max(s.z_range(q)[1] for q in self.row if self.on_belt(q))
            yield _to(ex, np.array([-0.08 * k, self.belt["y"], tall + 0.07 * max(k, 0.6)]), along, False, 0.8)
        else:
            raise ex.stuck("no part comes")
        self.target = p
        grasp, yaw = ex._grasp(p)
        if self.word in ROUND:
            yaw = _yaw_along(ex, 0.0)
            grasp = np.array([*s.centre(p)[:2], grasp[2]])
            if ex.env.kind.one_jaw:
                d = s.R_base @ np.array([np.cos(yaw), np.sin(yaw), 0])
                grasp[:2] += d[:2] * max(0.0, JAW / 2 - p.size[:2].min() / 2 - 0.01)
        rot, off = ex.env.kin.top_down(yaw), grasp - s.centre(p)
        over, good = ex._above(grasp)[2], 0
        lead = np.array([s.speed * LAG, 0.0])

        def point(z):                                                       # some arms follow slower than others: correct the lead all the time
            lead[:] = np.clip(lead + 0.12 * np.clip((s.centre(p) + off)[:2] - _hand(ex)[:2], -0.01, 0.01), -0.035, 0.035)
            return np.array([*(s.centre(p) + off)[:2] + lead, z])

        for _ in range(110):                                                # above it, and along with it
            yield _to(ex, point(over), rot, False)
            err = _hand(ex)[:2] - (s.centre(p) + off)[:2]
            good = good + 1 if np.linalg.norm(err) < 0.007 and abs(_hand(ex)[2] - over) < 0.03 else 0
            if good >= 3:
                break
        else:
            raise ex.stuck("could not follow the part")
        for _ in range(45):                                                 # down
            yield _to(ex, point(grasp[2]), rot, False, 1.0, 0.55)
            if _hand(ex)[2] - grasp[2] < 0.005:
                break
        for _ in range(6):
            yield _to(ex, point(grasp[2]), rot, True)
        begin, rise = _set_hand(ex), 0.045 if ex.env.kind.on_table else 0.12      # a small arm cannot go so high
        for i in range(30):                                                 # up, at first still along with the belt
            now = _set_hand(ex)
            yield _to(ex, np.array([now[0] + (s.speed * CONTROL_DT if i < 5 else 0), begin[1], begin[2] + rise + 0.03]), rot, True, 0.9)
            if _hand(ex)[2] > begin[2] + rise:
                break
        return (p, rot) if s.touching(p) else None

    def drop(self, ex, p, i):
        """Into place i of the box."""
        s, k = self.scene, self.k
        along, goal = _yaw_along(ex, self.turned), self.slot(i)
        if ex.env.kind.on_table:                                            # let go above the box, not far from its middle
            goal = 0.5 * goal + 0.5 * self.box_at[:2]
        hang = _set_hand(ex)[2] - s.z_range(p)[0]
        inside = [s.z_range(q)[1] for q in self.placed if q is not p and q is not self.dest and self.in_box(q)]
        high = max([self.box_at[2] + fixtures.BOX[2] * k] + inside) + hang + 0.03
        now = _set_hand(ex)
        rot = ex.env.kin.top_down(_best_yaw(ex, np.array([*goal, high]), _both(along) + _both(along + np.pi / 2)))
        yield from _go(ex, np.array([*now[:2], max(now[2], high)]), ex.env.ctrl.rot.copy(), True, 0.9)
        shift = _set_hand(ex)[:2] - s.centre(p)[:2]
        yield from _go(ex, np.array([*(goal + shift), high]), rot, True)
        shift = _set_hand(ex)[:2] - s.centre(p)[:2]
        low = self.box_at[2] + 0.006 * k + 0.012 + _set_hand(ex)[2] - s.z_range(p)[0]
        if ex.env.kind.on_table:                                            # its hand is too wide to go into the box
            low = high - 0.02
        yield from _go(ex, np.array([*(goal + shift), low]), rot, True, 0.7)
        yield from ex._wait(False, 4)
        yield from _go(ex, np.array([*(goal + shift), high + 0.01]), rot, False, 0.9)

    def free_slot(self):
        s = self.scene
        inside = [s.centre(q)[:2] for q in self.placed if q is not self.dest and self.in_box(q)]
        for i in range(4):
            if all(np.linalg.norm(self.slot(i) - c) > 0.06 * self.k for c in inside):
                return i
        raise NoRoom("the box is full")


class Pack(Line):
    name, limit = "pack", 750

    def already(self):
        return int(self.rng.choice([1, 2, 3], p=[0.25, 0.4, 0.35]))

    def build(self, spot, place):
        super().build(spot, place)
        a = MANY.get(self.word, self.word + ("es" if self.word.endswith("x") else "s"))
        self.say(f"pack the {a} in the box", f"put the {a} in the box", f"fill the box with {a}", f"take the {a} off the line and put them in the box",
                 f"pack the {a}", f"pack one box of {a}", f"pack the {a} into the box", f"place the {a} in the box", f"put the {a} into the box", f"pick the {a} from the belt and put them in the box",
                 f"take the {a} from the belt and pack them in the box", f"load the box with {a}", f"fill one box with the {a} from the belt", f"move the {a} from the line into the box",
                 f"pick up the {a} from the line and pack them", f"collect the {a} in the box", f"please pack the {a} in the box", f"the {a} on the belt go in the box")

    def wanted(self):
        return self.row

    def done(self, scene):
        inside = [p for p in self.placed if p is not self.dest and self.in_box(p)]
        return len(inside) >= 4 and all(self.loose(p) for p in inside)

    def teach(self, ex):
        while sum(self.in_box(p) for p in self.placed if p is not self.dest) < 4:
            p, _ = yield from self.fetch(ex)
            yield from self.drop(ex, p, self.free_slot())
        yield from ex._wait(False, 10)


class Sort(Line):
    name, limit, dest_word, kind_inside = "sort", 600, "red box", "rusty"

    def words(self):
        return RUSTY

    def already(self):
        return int(self.rng.integers(0, 3))

    def choose_bad(self, at, n):
        k = self.belt["k"]
        there = np.flatnonzero((at > -0.75 * k) & (at < -0.22 * k))
        self.bad = int(self.rng.choice(there))

    def build(self, spot, place):
        super().build(spot, place)
        a = self.word
        self.say(f"put the rusty {a} in the red box", f"take the rusty {a} off the line and put it in the red box", f"take out the rusty {a}",
                 f"remove the rusty {a}", f"remove the rusty {a} from the belt", f"sort out the rusty {a}", f"take the rusty {a} off the belt", f"throw the rusty {a} in the red box",
                 f"pick up the rusty {a} and put it in the red box", f"take out the bad {a}", f"remove the bad {a} from the line", f"put the bad {a} in the red box", f"move the rusty {a} into the red box")

    def wanted(self):
        return [self.row[self.bad]]

    def done(self, scene):
        good = [p for i, p in enumerate(self.row) if i != self.bad]
        return self.in_box(self.row[self.bad]) and self.loose(self.row[self.bad]) and not any(self.in_box(p) for p in good)

    def teach(self, ex):
        p, _ = yield from self.fetch(ex)
        yield from self.drop(ex, p, self.free_slot())
        yield from ex._wait(False, 10)


# ---------------------------------------------------------------- on a table
class Fit(Case):
    name, kinds = "fit", (5, 7, 9, 14, 15, 15)

    def build(self, spot, place):
        a = str(self.rng.choice(RINGS))
        self.dest = self.stand_on(spot, "pin", 0.10)
        self.target = self.item(a, (0, 0), self.rng.uniform(-np.pi, np.pi), "ring")
        self.placed.pop()
        self.target.xy = self.free(spot, self.target.radius + 0.025)
        self.placed.append(self.target)
        others = [w for w in ("bolt", "battery", "screwdriver", "valve", "shaft") if self.rng.random() < 0.35][:2]
        self.extras(spot, others)
        self.must_see = [self.target, self.dest]
        self.say(f"put the {a} on the pin", f"fit the {a} on the pin", f"place the {a} on the pin", f"mount the {a} on the pin", f"push the {a} onto the pin",
                 f"put the {a} onto the pin", f"slide the {a} over the pin", f"pick up the {a} and put it on the pin")

    def extras(self, spot, words):
        for w in words:
            p = self.item(w, (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            try:
                p.xy = self.free(spot, p.radius + 0.01, gap=0.05)
                self.placed.append(p)
            except NoRoom:
                pass

    def begin(self, scene):
        super().begin(scene)
        self.foot, self.top = self.at(self.dest, (0, 0, 0.014)), self.at(self.dest, (0, 0, 0.076))

    def points(self):
        t = self.scene.centre(self.target)
        return [([[*self.top[:2], self.top[2] + 0.06 * self.k], self.top], _any(self)), ([t], _any(self))]

    def done(self, scene):
        p = self.target
        return bool(np.linalg.norm(scene.centre(p)[:2] - self.foot[:2]) < 0.012 and scene.z_range(p)[0] < self.foot[2] + 0.015 and scene.tilt(p) < 10 and self.loose(p))

    def teach(self, ex):
        p = self.target
        yield from take(ex, p)
        yield from put(ex, p, self.top[:2], self.top[2] - 0.022 * self.k, up=0.09 * self.k, exact=0.025)
        yield from ex._wait(False, 10)


def take(ex, p, z=None, rise=0.10, tries=3):
    """Take a standing object. z: height of the hand, when not the usual one. Returns how the hand is turned.
    When the object slips, go up, open and try again; what went wrong is not meant to be learned."""
    s = ex.env.scene
    ex.under = None if z is None else z - s.z_range(p)[1]                    # to take it in the same way again
    if ex.oops("grasp"):
        over, yaw = ex._options(p)[0]
        ex.free = True
        yield from _go(ex, ex._above(over), ex.env.kin.top_down(yaw), False)
        ex.free = False
        yield from ex._miss(p)
        if s.tilt(p) > 12:
            yield from stand_up(ex, p)
        z = None if z is None else s.z_range(p)[1] + ex.under
    for k in range(tries):
        begin, pick = ex.env.steps, None
        for last in (False, True):
            ways = ex._options(p, True)
            if pick is None:                                                # the first one that the arm gets to
                ways = ways[ex.way % len(ways):] + ways[:ex.way % len(ways)]
                good = [w for w in ways if _reach(ex, [ex._above(w[0]), w[0] + [0, 0, 0.004]], [w[1]])[0] < 0.006]
                pick = (good or ways)[0]
            grasp, yaw = min(ways, key=lambda w: abs(w[1] - pick[1]) + 5 * np.linalg.norm(w[0] - pick[0]))   # look again: it may have moved a little
            grasp[2] = (z if z is not None else grasp[2]) - 0.003 * k
            rot = ex.env.kin.top_down(yaw)
            if not last:
                ex.free = True
                yield from _go(ex, ex._above(grasp), rot, False)
                ex.free = False
        yield from _go(ex, grasp, rot, False, 0.6)
        yield from ex._wait(True, 6)
        yield from _go(ex, grasp + [0, 0, rise if not ex.env.kind.on_table else 0.06], rot, True, 0.7)
        if s.touching(p):
            return rot
        ex.forget(begin)
        if s.tilt(p) > 12 or k == tries - 1:
            raise ex.stuck("object slipped")
        yield from ex._up_and_open(p, rot)
        ex.way += 1


def _yaw(ex):
    c = ex.env.ctrl.rot[:, ex.env.kin.close_axis]
    return np.arctan2(c[1], c[0])


def stand_up(ex, p):
    """An object lies or leans: hold it with a hand that leans to one side, lean to the other side, and put it down upright."""
    s, kin, z = ex.env.scene, ex.env.kin, np.array([0, 0, 1.0])
    if s.tilt(p) < 12:
        return
    if p.word in ROUND_THINGS or p.kind.grasp != "body" or ex.env.kind.one_jaw:
        raise ex.stuck("fell over, cannot stand it up")
    axis, long = s.rotation(p)[:, 2], p.size[2]
    if long < 1.3 * p.size[:2].min():
        raise ex.stuck("fell over, too short to stand it up")
    if ex.beside and ex.rng.random() < 0.3:
        yield from _hold_it_flat(ex, p)
        axis = s.rotation(p)[:, 2]
        if s.tilt(p) < 12:
            return
    n = np.cross(axis, z)
    n /= np.linalg.norm(n)                                                  # turning about n by phi brings it upright; the fingers close along n
    phi = np.radians(s.tilt(p))
    grasp = s.centre(p) + axis * min(0.12 * long, 0.02)
    lean = lambda yaw, a: s.R_base.T @ rotmat(a * n) @ s.R_base @ kin.top_down(yaw)
    first = np.arctan2(n[1], n[0]) - s.spot.yaw
    now, best = _yaw(ex), None

    def reaches(y, way):
        """Can the arm go through these points (world) with the hand leaning by these angles, one after the other?"""
        q, worst = ex.env.ctrl.q.copy(), 0.0
        for a, point in way:
            goal, rot = s.to_base(point), lean(y, a)
            for _ in range(60):
                pos, r = kin.fk(q)
                e, w = goal - pos, rotvec(rot @ r.T)
                left = np.linalg.norm(e) + 0.1 * np.linalg.norm(w)
                if left < 0.004:
                    break
                q = kin.ik(q, pos + e * min(1, MAX_MOVE / max(np.linalg.norm(e), 1e-9)), rotmat(w * min(1, 0.6 * MAX_TURN / max(np.linalg.norm(w), 1e-9))) @ r)
            worst = max(worst, left)
            if worst >= 0.008:
                return False
        return True

    cells, free = s.spot.cells, s.spot.margin > p.size[:2].max() / 2 + 0.035
    for q in s.placed:                                                      # free points to stand it on, the nearest first
        if q is not p:
            free = free & (np.linalg.norm(cells - s.centre(q)[:2], axis=1) > p.size[:2].max() / 2 + getattr(q, "room", q.radius) + 0.045)
    r = np.linalg.norm(cells - s.spot.base[:2], axis=1)
    free = free & (r > ex.env.kind.near) & (r < 0.60)
    if not free.any():
        raise ex.stuck("fell over, no room to stand it up")
    there = cells[free][np.argsort(np.linalg.norm(cells[free] - s.centre(p)[:2], axis=1))]
    there = there[np.unique(np.r_[0, np.linspace(0, len(there) - 1, 7).astype(int)])]
    yaws = [y for y in sorted((first + k * np.pi for k in range(-3, 4)), key=lambda y: abs(y - now)) if abs(y - now) <= np.pi * 0.8]
    parts = [0.5, 0.42, 0.58, 0.34, 0.66]                                   # so much of the way it leans when it takes the object, the rest when it puts it down
    parts = parts[ex.way % 5:] + parts[:ex.way % 5]
    for y, part in ((y, part) for part in parts for y in yaws):
        a, b = -part * phi, (1 - part) * phi
        if not reaches(y, [(a, grasp + up * z) for up in (0.10, 0.0, 0.12)] + [(b, grasp + 0.12 * z)]):
            continue
        xy = next((c for c in there if reaches(y, [(b, np.array([*c, s.spot.height + h])) for h in (0.55 * long + 0.10, 0.55 * long)])), None)
        if xy is not None:
            best = y
            break
    if best is None:
        raise ex.stuck("fell over, the hand cannot lean so far")
    down, up = lean(best, a), lean(best, b)
    high = max([s.z_range(q)[1] for q in s.placed if q is not p] + [grasp[2]]) + 0.04
    if ex.aside():                                                          # the hand is already there but still straight: the policy has to begin to lean
        yield from _arrive_straight(ex, grasp, best, a, down, high)
    ex.free = True
    yield from _go(ex, np.array([*grasp[:2], max(high, grasp[2] + 0.10)]), down, False)
    ex.free = False
    yield from _go(ex, grasp + [0, 0, 0.002], down, False, 0.6)
    yield from ex._wait(True, 6)
    yield from _go(ex, grasp + [0, 0, 0.12], down, True, 0.7)
    if not s.touching(p):
        raise ex.stuck("fell over and slipped")
    yield from _go(ex, _set_hand(ex), up, True, 0.7)
    now = _set_hand(ex)
    over = max([s.z_range(q)[1] for q in s.placed if q is not p] + [s.spot.height]) + now[2] - s.z_range(p)[0] + 0.02
    if np.linalg.norm(xy - s.centre(p)[:2]) > 0.02:
        yield from _go(ex, np.array([*now[:2], max(now[2], over)]), up, True, 0.9)
        yield from _go(ex, np.array([*(xy + now[:2] - s.centre(p)[:2]), max(now[2], over)]), up, True, 0.9)
    left = np.cross(s.rotation(p)[:, 2], z)                                 # it may have turned a little in the fingers
    if 2 < s.tilt(p) < 25:
        up = s.R_base.T @ rotmat(left) @ s.R_base @ ex.env.ctrl.rot
        yield from _go(ex, _set_hand(ex), up, True, 0.5)
    now = _set_hand(ex)
    yield from _go(ex, now - [0, 0, s.z_range(p)[0] - s.spot.height - 0.002], up, True, 0.6)
    yield from ex._wait(False, 6)
    out = s.R_base @ ex.env.ctrl.rot[:, kin.out_axis] * -kin.out_sign       # back the way the fingers point
    yield from _go(ex, _set_hand(ex) + 0.07 * out * np.sign(out[2]), up, False, 0.8)
    yield from _go(ex, _set_hand(ex) + [0, 0, 0.05], kin.top_down(_yaw(ex)), False, 0.9)
    yield from ex._wait(False, 3)
    if s.tilt(p) > 12:
        raise ex.stuck("does not stand")


def _arrive_straight(ex, grasp, yaw, a, down, high):
    """Come to a point above the lying object as if to take it from above (not learned), then lean there (learned). Without this every
    demo leans on the way, and the policy only learns to go on leaning, never to begin."""
    s, rng = ex.env.scene, ex.rng
    straight, off = ex.env.kin.top_down(yaw), rng.uniform(-0.03, 0.03, 2)
    over = np.array([*(grasp[:2] + off), max(high, grasp[2] + 0.10)])
    ex.learn = False
    try:
        yield from _go(ex, over, straight, False)
        yield from _go(ex, np.array([*over[:2], grasp[2] + rng.uniform(0.035, 0.14)]), straight, False, 0.8)
        yield from ex._wait(False, int(rng.integers(0, 4)))
    finally:
        ex.learn = True
    begin = ex.env.steps
    yield from _go(ex, np.array([*grasp[:2], grasp[2] + 0.10]), down, False, rng.uniform(0.4, 0.8))
    ex.fixes.append((begin, ex.env.steps))


def _hold_it_flat(ex, p):
    """It took the lying object from straight above, so it cannot be put down upright: put it back and let go. Only the way back is learned."""
    s, rng, kin = ex.env.scene, ex.rng, ex.env.kin
    axis = s.rotation(p)[:, 2]
    yaws = _both(np.arctan2(axis[1], axis[0]) + np.pi / 2)
    grasp = s.centre(p) + [0, 0, 0.002]
    yaw = _best_yaw(ex, [grasp + [0, 0, 0.10], grasp], yaws)
    rot, high = kin.top_down(yaw), max([s.z_range(q)[1] for q in s.placed if q is not p] + [grasp[2]]) + 0.04
    ex.learn = False
    try:
        yield from _go(ex, np.array([*grasp[:2], max(high, grasp[2] + 0.10)]), rot, False)
        yield from _go(ex, grasp, rot, False, 0.6)
        yield from ex._wait(True, 6)
        yield from _go(ex, grasp + [0, 0, rng.uniform(0.03, 0.12)], rot, True, 0.7)
        yield from ex._wait(True, int(rng.integers(0, 6)))
    finally:
        ex.learn = True
    if not s.touching(p):
        raise ex.stuck("fell over and slipped")
    yield from _go(ex, _set_hand(ex) - [0, 0, s.z_range(p)[0] - s.spot.height - 0.002], rot, True, 0.6)
    yield from ex._wait(False, 6)
    yield from _go(ex, _set_hand(ex) + [0, 0, 0.09], rot, False, 0.8)


def _wrong_place(ex, p, goal_xy, low, rot, high, how):
    """Put it down beside its place, on purpose. rim: notice it while the object is still in the hand. drop: let go first."""
    s, rng = ex.env.scene, ex.rng
    a, far = rng.uniform(-np.pi, np.pi), rng.uniform(0.012, 0.045)
    xy = goal_xy + far * np.array([np.cos(a), np.sin(a)])
    ex.learn = False
    try:
        yield from _go(ex, np.array([*(xy + _set_hand(ex)[:2] - s.centre(p)[:2]), high]), rot, True, 0.8)
        still = 0
        for _ in range(60):                                                 # down, until it stands on something
            before = s.z_range(p)[0]
            if before < low + 0.002 or still > 2:
                break
            yield _to(ex, _set_hand(ex) - [0, 0, 0.006], rot, True, 0.5)
            still = still + 1 if before - s.z_range(p)[0] < 0.0012 else 0
        if how == "rim":
            yield from ex._wait(True, int(rng.integers(0, 5)))
            ex.learn = True
            yield from _go(ex, _set_hand(ex) + [0, 0, rng.uniform(0.03, 0.05)], rot, True, 0.8)
            if not s.touching(p) or s.tilt(p) > 25:
                raise ex.stuck("lost it at the wrong place")
            return
        yield from ex._wait(False, 5)
        if rng.random() < 0.6:
            yield from _go(ex, _set_hand(ex) + [0, 0, rng.uniform(0.04, 0.09)], rot, False, 0.8)
            yield from ex._wait(False, int(rng.integers(0, 4)))
    finally:
        ex.learn = True
    over = max(s.z_range(q)[1] for q in s.placed) + 0.06
    yield from _go(ex, np.array([*_set_hand(ex)[:2], max(_set_hand(ex)[2], over)]), ex.env.kin.top_down(_yaw(ex)), False, 0.9)
    yield from stand_up(ex, p)
    yield from take(ex, p, None if ex.under is None else s.z_range(p)[1] + ex.under)


def _arrive_beside(ex, p, goal_xy, low, rot, high):
    """Bring the held object to a point 0.5 to 4 cm beside its place, at any height above what stands there, and from there sideways over
    the place. Only the way sideways is meant to be learned. The hand comes straight to the wrong point, so its path does not tell where
    the place is: the policy has to look."""
    s, rng = ex.env.scene, ex.rng
    a, far = rng.uniform(-np.pi, np.pi), rng.uniform(0.005, 0.04)
    wrong = goal_xy + far * np.array([np.cos(a), np.sin(a)])
    hand = lambda xy: xy + _set_hand(ex)[:2] - s.centre(p)[:2]              # where the hand must be to have the object there
    near = [s.z_range(q)[1] for q in s.placed if q is not p and np.linalg.norm(s.centre(q)[:2] - goal_xy) < q.radius + p.radius + 0.05]
    ex.learn = False
    try:
        yield from _go(ex, np.array([*hand(wrong), high]), rot, True)
        now = _set_hand(ex)
        least = now[2] - s.z_range(p)[0] + max(near + [low]) + 0.012
        yield from _go(ex, np.array([*hand(wrong), rng.uniform(min(least, high), high + 0.03)]), rot, True, 0.7)
        yield from ex._wait(True, int(rng.integers(0, 4)))                   # sometimes it stands still there, sometimes it does not
    finally:
        ex.learn = True
    begin, speed = ex.env.steps, rng.uniform(0.12, 0.35)                     # slow: more pictures of how the place comes nearer
    yield from _go(ex, np.array([*hand(goal_xy), _set_hand(ex)[2]]), rot, True, speed)
    ex.fixes.append((begin, ex.env.steps))


def put(ex, p, goal_xy, low, rot=None, up=0.09, exact=False):
    """Bring the held object over a point, let it down until its bottom is at height low, let go and go up. rot: how to hold it
    there, or a function that says so when the object is in the hand."""
    turned = rot if callable(rot) else None
    rot = turned() if turned else rot
    how = ex.oops("rim", "drop", "drop")
    if how:
        s = ex.env.scene
        others = [s.z_range(q)[1] for q in s.placed if q is not p and getattr(q, "z", None) is None] + [low]
        hand, keep = _set_hand(ex), ex.env.ctrl.rot.copy()
        high = max(hand[2], max(others) + hand[2] - s.z_range(p)[0] + 0.03)
        yield from _go(ex, np.array([*hand[:2], high]), keep, True, 0.9)
        yield from _wrong_place(ex, p, goal_xy, low, keep if rot is None else rot, high, how)
        rot = turned() if turned else rot
    s = ex.env.scene
    hang = _set_hand(ex)[2] - s.z_range(p)[0]
    now = _set_hand(ex)
    far = np.linalg.norm(goal_xy - s.centre(p)[:2]) > 0.02
    others = [s.z_range(q)[1] for q in s.placed if q is not p and getattr(q, "z", None) is None] + [low]
    high = (max(others) if far else low) + hang + 0.03
    rot = ex.env.ctrl.rot.copy() if rot is None else rot
    yield from _go(ex, np.array([*now[:2], max(now[2], high)]), ex.env.ctrl.rot.copy(), True, 0.9)
    beside = ex.aside()
    if beside:
        yield from _arrive_beside(ex, p, goal_xy, low, rot, max(now[2], high))
    for speed in () if beside else (1.0, 0.5):                              # turning may have moved the object in the hand: look again
        shift = _set_hand(ex)[:2] - s.centre(p)[:2]
        yield from _go(ex, np.array([*(goal_xy + shift), max(now[2], high) if speed == 1.0 else _set_hand(ex)[2]]), rot, True, speed)
    if not s.touching(p):
        raise ex.stuck("object lost on the way")
    if exact:
        now = _set_hand(ex)
        yield from _go(ex, now - [0, 0, max(0.0, s.z_range(p)[0] - low - exact)], rot, True, 0.7)
        yield from _sink(ex, p, goal_xy, rot, low)
    else:
        now = _set_hand(ex)
        yield from _go(ex, now - [0, 0, s.z_range(p)[0] - low], rot, True, 0.6)
    yield from ex._wait(False, 6)
    yield from _go(ex, _set_hand(ex) + [0, 0, up if not ex.env.kind.on_table else 0.06], rot, False, 0.8)


def _turned_like(ex, p, yaw_world):
    """The turns of the hand with which the held long object p lies along this direction."""
    R = ex.env.scene.rotation(p)
    long = 0.0 if p.size[0] >= p.size[1] else np.pi / 2
    now = np.arctan2(R[1, 0], R[0, 0]) + long
    c = ex.env.ctrl.rot[:, ex.env.kin.close_axis]
    turn = (yaw_world - now + np.pi / 2) % np.pi - np.pi / 2
    return _both(np.arctan2(c[1], c[0]) + turn)


def press(ex, top, down):
    """With closed fingers on a button whose top is here (world), until down() is true, and up again."""
    s = ex.env.scene
    tips = _any(ex)
    yaw = _best_yaw(ex, [top + _tip(ex, tips[0]) + [0, 0, 0.09], top + _tip(ex, tips[0])], tips)
    rot, top = ex.env.kin.top_down(yaw), top + _tip(ex, yaw)
    if ex.beside and ex.rng.random() < 0.5 * ex.beside:                     # down, but not far enough, and up again; the button does not light up, so once more
        ex.learn = False
        a, far = ex.rng.uniform(-np.pi, np.pi), ex.rng.uniform(0.0, 0.03)
        over = top + [far * np.cos(a), far * np.sin(a), 0.0]
        yield from _go(ex, over + [0, 0, 0.09], rot, True)
        for _ in range(int(ex.rng.integers(1, 3))):
            yield from _go(ex, over + [0, 0, ex.rng.uniform(0.012, 0.05)], rot, True, 0.7)
            yield from _go(ex, over + [0, 0, ex.rng.uniform(0.06, 0.13)], rot, True, 0.8)
        ex.learn = True
        yield from _go(ex, top + [0, 0, 0.03], rot, True, 0.6)
    elif ex.oops("hover") or ex.aside():                                      # it stands somewhere above and does not go down
        ex.learn = False
        a, far, high = ex.rng.uniform(-np.pi, np.pi), ex.rng.uniform(0.0, 0.045), ex.rng.uniform(0.012, 0.07)
        yield from _go(ex, top + [far * np.cos(a), far * np.sin(a), 0.09], rot, True)
        yield from _go(ex, top + [far * np.cos(a), far * np.sin(a), high], rot, True, 0.7)
        yield from ex._wait(True, int(ex.rng.integers(0, 12)))
        ex.learn, begin = True, ex.env.steps
        yield from _go(ex, top + [0, 0, max(0.02, high)], rot, True, ex.rng.uniform(0.12, 0.35) if ex.beside else 0.7)
        ex.fixes.append((begin, ex.env.steps))
    else:
        yield from _go(ex, top + [0, 0, 0.09], rot, True)
        yield from _go(ex, top + [0, 0, 0.03], rot, True, 0.7)
    for _ in range(45):
        if down():
            break
        now = _set_hand(ex)
        yield _to(ex, np.array([*top[:2], max(now[2] - 0.008, top[2] - 0.03)]), rot, True, 0.5)
    else:
        raise ex.stuck("the button does not go down")
    if ex.beside:                                                           # the robot cannot feel when it is down: press on, and stay there for a moment
        now = _set_hand(ex)
        for _ in range(3):
            yield _to(ex, np.array([*top[:2], max(now[2] - 0.008, top[2] - 0.03)]), rot, True, 0.5)
            now = _set_hand(ex)
        yield from ex._wait(True, 3)
    yield from _go(ex, top + [0, 0, 0.09], rot, True, 0.8)


class Battery(Case):
    name, kinds, limit = "battery", (7, 9, 14, 15, 15), 600

    def build(self, spot, place):
        self.device = self.stand_on(spot, "device", 0.115)
        self.hole = np.array(self.plan_of(self.device).at)
        c, s = np.cos(self.device.yaw), np.sin(self.device.yaw)
        mid = self.device.item.centre * self.k
        x, y = self.hole[:2] * self.k - mid[:2]
        at = self.device.xy + [c * x - s * y, s * x + c * y]
        self.old = self.item("battery", at, self.rng.uniform(-np.pi, np.pi), "old", z=spot.height + (self.hole[2] - fixtures.WELL) * self.k)
        self.old.room = 0.0
        self.dest = self.item("tray", (0, 0), self.rng.uniform(-np.pi, np.pi))
        self.placed.pop()
        self.dest.xy = self.free(spot, self.dest.size[:2].min() / 2 + 0.02)
        self.placed.append(self.dest)
        self.new = self.item("battery", (0, 0), self.rng.uniform(-np.pi, np.pi))
        self.placed.pop()
        self.new.xy = self.free(spot, 0.05)
        self.placed.append(self.new)
        self.target, self.must_see = self.old, [self.old, self.new, self.dest]
        self.say("replace the battery", "change the battery", "put the new battery in the device", "swap the battery", "take out the old battery and put in the new one",
                 "change the battery of the device", "replace the old battery with the new one", "put a new battery in the device")

    def points(self):
        s, hole = self.scene, self.at(self.device, self.hole)
        return [([hole + [0, 0, 0.09], hole + [0, 0, 0.017]], _any(self)), ([s.centre(self.new)], _any(self)), ([s.centre(self.dest) + [0, 0, 0.05]], _any(self))]

    def in_device(self, p):
        hole = self.at(self.device, self.hole)
        s = self.scene
        return np.linalg.norm(s.centre(p)[:2] - hole[:2]) < 0.012 and s.z_range(p)[0] < hole[2] - 0.6 * fixtures.WELL * self.k and s.tilt(p) < 15

    def done(self, scene):
        return bool(self.in_device(self.new) and self.loose(self.new) and scene.touching(self.old, self.dest) and self.loose(self.old))

    def teach(self, ex):
        s, k = self.scene, self.k
        hole = self.at(self.device, self.hole)
        self.target = self.old
        rot = yield from take(ex, self.old, max(hole[2] + 0.017, s.z_range(self.old)[1] - 0.03))
        now, hang = _set_hand(ex), _set_hand(ex)[2] - s.z_range(self.old)[0]
        high = max(s.z_range(q)[1] for q in self.placed if q is not self.old) + hang + 0.03
        yield from _go(ex, np.array([*now[:2], max(now[2], high)]), rot, True, 0.9)
        shift, tray = _set_hand(ex)[:2] - s.centre(self.old)[:2], s.centre(self.dest)
        yield from _go(ex, np.array([*(tray[:2] + shift), max(now[2], high)]), rot, True)
        yield from _go(ex, np.array([*(tray[:2] + shift), tray[2] + 0.004 + hang]), rot, True, 0.6)
        yield from ex._wait(False, 5)
        yield from _go(ex, _set_hand(ex) + [0, 0, ex.off], rot, False, 0.8)
        self.target = self.new
        low = s.z_range(self.new)[0]
        yield from take(ex, self.new, min(low + (fixtures.WELL + 0.022) * k, s.z_range(self.new)[1] - 0.012))
        yield from put(ex, self.new, hole[:2], hole[2] - 0.012 * k, up=0.09 * k, exact=0.020)
        yield from ex._wait(False, 10)


class Valve(Case):
    name, kinds = "valve", (5, 9, 10, 15, 15)
    high = 0.114                                   # of the point of the hand beside the lever

    def build(self, spot, place):
        self.dest = self.target = self.stand_on(spot, "pipe valve", 0.15, far=min(self.env.kind.far, 0.60))
        self.shut = bool(self.rng.random() < 0.6)
        self.shut = self.form == "close" if self.form else self.shut
        self.must_see = [self.dest]
        self.say(*(("close the valve", "turn off the valve", "shut the valve", "turn the valve off", "close the pipe valve") if self.shut else
                   ("open the valve", "turn on the valve", "turn the valve on", "open the pipe valve", "open up the valve")))
        self.r = self.plan_of(self.dest).grab_at

    def prepare(self, scene):
        """The lever as it is at the start."""
        self.scene = scene
        j = self.joint(self.dest, "lever")
        scene.d.qpos[j.qposadr[0]] = (0.0 if self.shut else np.pi / 2) + self.rng.uniform(-0.06, 0.06)

    def angle(self):
        return float(self.scene.d.qpos[self.joint(self.dest, "lever").qposadr[0]])

    def beside(self, a, behind, way):
        """Beside the end of the lever when it stands at angle a."""
        return self.at(self.dest, (self.r * np.cos(a) + way * behind * np.sin(a), self.r * np.sin(a) - way * behind * np.cos(a), self.high))

    def arc(self, way, tip=0.0):
        a, b = (0.0, np.pi / 2) if way > 0 else (np.pi / 2, 0.0)
        return [self.beside(a, 0.045, way) + tip + [0, 0, 0.08]] + [self.beside(x, 0.045 if x == a else 0.012, way) + tip for x in (a, (a + b) / 2, b)]

    def points(self):
        return [(self.arc(1 if self.shut else -1), _any(self))]

    def done(self, scene):
        a = self.angle()
        return bool((a > np.radians(80) if self.shut else a < np.radians(10)) and not scene.touching(self.dest))

    def teach(self, ex):
        way, turns = 1 if self.shut else -1, _any(ex)
        goal = np.pi / 2 if self.shut else 0.0
        yaw = _best_yaw(ex, self.arc(way, _tip(ex, turns[0])), turns)
        rot, tip = ex.env.kin.top_down(yaw), _tip(ex, yaw)
        point = lambda a, behind, z=0.0: self.beside(a, behind, way) + tip + [0, 0, z]
        start = self.angle()
        if ex.oops("hover") or ex.aside():                                  # it stands somewhere above the lever and does not go down
            ex.learn = False
            off = np.array([*ex.rng.uniform(-0.05, 0.05, 2), ex.rng.uniform(0.04, 0.09)])
            if ex.beside and ex.rng.random() < 0.5:                         # on the wrong side of the lever, where pushing moves nothing
                off[:2] = (point(start, -0.045) - point(start, 0.02))[:2] + 0.4 * off[:2]
            yield from _go(ex, point(start, 0.02) + off, rot, True)
            yield from ex._wait(True, int(ex.rng.integers(0, 12)))
            ex.learn, begin = True, ex.env.steps
            yield from _go(ex, point(start, 0.045, max(0.03, off[2])), rot, True, ex.rng.uniform(0.12, 0.35) if ex.beside else 0.8)
            ex.fixes.append((begin, ex.env.steps))
        else:
            yield from _go(ex, point(start, 0.045, 0.09), rot, True)
        yield from _go(ex, point(start, 0.045), rot, True, 0.7)
        for _ in range(110):
            a = self.angle()
            if way * (goal - a) < np.radians(4):
                break
            yield _to(ex, point(a + way * 0.16, 0.012), rot, True, 0.45)
        else:
            raise ex.stuck("the lever does not turn")
        yield from _go(ex, point(self.angle(), 0.035), rot, True, 0.6)
        yield from _go(ex, point(self.angle(), 0.035, 0.09), rot, True, 0.9)
        yield from ex._wait(True, 10)


class Button(Case):
    name, kinds, limit = "button", (5, 7, 9, 14, 15), 300
    high = 0.018                                   # of a button above the panel

    def build(self, spot, place):
        self.dest = self.target = self.stand_on(spot, "button panel", 0.15)
        self.colours = list(self.plan_of(self.dest).buttons)
        rare = np.array([3.0 if c == "blue" else 1.0 for c in self.colours])
        self.colour = str(self.rng.choice(self.colours, p=rare / rare.sum()) if self.env.cfg.even else self.rng.choice(self.colours))
        self.must_see = [self.dest]
        self.say(f"press the {self.colour} button", f"push the {self.colour} button", f"hit the {self.colour} button", f"press the {self.colour} one", f"press {self.colour}", f"use the {self.colour} button")

    def begin(self, scene):
        super().begin(scene)
        self.pressed = []
        self.where = {c: scene.m.body(f"obj{self.placed.index(self.dest)}/button_{c}").id for c in self.colours}

    def update(self, scene):
        """A pressed button lights up and stays lit."""
        for c, b in self.where.items():
            if c not in self.pressed and scene.d.qpos[self.joint(self.dest, f"button_{c}").qposadr[0]] > 0.0045:
                self.pressed.append(c)
                for g in np.flatnonzero(scene.m.geom_bodyid == b):
                    if scene.m.geom_matid[g] >= 0:
                        scene.m.mat_emission[scene.m.geom_matid[g]] = 1.0

    def done(self, scene):
        return self.pressed == [self.colour] and not scene.touching(self.dest)

    def points(self):
        top = self.scene.d.xpos[self.where[self.colour]] + [0, 0, self.high * self.k]
        return [([top + [0, 0, 0.09], top], _any(self))]

    def teach(self, ex):
        yield from press(ex, self.scene.d.xpos[self.where[self.colour]] + [0, 0, self.high * self.k], lambda: self.pressed)
        yield from ex._wait(True, 10)


class Toolbox(Case):
    name, kinds = "toolbox", (5, 7, 14, 15, 15)

    def build(self, spot, place):
        p = self.dest = self.target = self.stand_on(spot, "toolbox", 0.17, far=min(self.env.kind.far, 0.55))
        away = np.arctan2(*(p.xy - spot.base[:2])[::-1])
        p.yaw = float(away - np.pi / 2 + self.rng.uniform(-1.2, 1.2))         # the hinge is on the far side or at the left or right
        self.Y, _ = self.plan_of(p).lid
        self.must_see = [p]
        self.say("close the toolbox", "shut the toolbox", "close the lid of the toolbox", "close the lid", "shut the lid of the toolbox", "put the lid down")

    def prepare(self, scene):
        self.scene = scene
        scene.d.qpos[self.joint(self.dest, "lid").qposadr[0]] = -1.82

    def angle(self):
        return float(self.scene.d.qpos[self.joint(self.dest, "lid").qposadr[0]])

    def path(self):
        """Above the box, over the lid, down behind it, and forward."""
        return [self.at(self.dest, (0, self.Y / 2 + y, 0.087 + z)) for y, z in ((0.0, 0.30), (0.115, 0.27), (0.115, 0.115), (0.03, 0.115))]

    def points(self):
        return [(self.path(), _both(_yaw_along(self, self.dest.yaw), 0.4))]

    def done(self, scene):
        return self.angle() > -0.06 and not scene.touching(self.dest)

    def teach(self, ex):
        back, high = 0.115, 0.115
        yaw = _best_yaw(ex, self.path(), _both(_yaw_along(ex, self.dest.yaw), 0.4))
        rot, tip = ex.env.kin.top_down(yaw), _tip(ex, yaw)
        point = lambda y, z: self.at(self.dest, (0, self.Y / 2 + y, 0.087 + z)) + tip
        yield from _go(ex, point(0.0, 0.30), rot, True)
        yield from _go(ex, point(back, 0.27), rot, True, 0.8)
        yield from _go(ex, point(back, high), rot, True, 0.6)
        for _ in range(90):
            if self.angle() > -1.20:
                break
            now = _set_hand(ex)
            yield _to(ex, now + (self.at(self.dest, (0, -1, 0)) - self.at(self.dest, (0, 0, 0))) / self.k * 0.012, rot, True, 0.4)
        else:
            raise ex.stuck("the lid does not move")
        yield from _go(ex, _set_hand(ex) + [0, 0, 0.12], rot, True, 0.9)
        yield from ex._wait(True, 30)


PARTS = ("metal block", "gear", "bearing", "hex nut")           # what fits into the place of the machine and of the tester


class Nest(Case):
    """A part and something with a place for it (fixtures._nest)."""
    station = ""

    def nest(self, z=0.0):
        n = self.plan_of(self.dest).nest
        return self.at(self.dest, (n[0], n[1], n[2] + z))

    def in_nest(self, p):
        """Station and p must be placed."""
        s, n = self.scene, self.plan_of(self.dest).nest
        v = s.rotation(self.dest).T @ (s.centre(p) - s.d.xpos[self.dest.body]) / self.k
        return abs(v[0] - n[0]) < fixtures.NEST[0] / 2 and abs(v[1] - n[1]) < fixtures.NEST[1] / 2 and s.z_range(p)[0] < self.nest(0.008)[2] and s.tilt(p) < 10

    def put_inside(self, a, option=""):
        """A part that lies in the nest at the start."""
        n = np.array(self.plan_of(self.dest).nest)
        mid, (c, s) = self.dest.item.centre * self.k, (np.cos(self.dest.yaw), np.sin(self.dest.yaw))
        x, y = n[:2] * self.k - mid[:2]
        p = self.item(a, self.dest.xy + [c * x - s * y, s * x + c * y], self.dest.yaw + self.rng.uniform(-0.05, 0.05), option, z=self.env_height + (n[2] + 0.0012) * self.k)
        p.room = 0.0
        return p

    def load(self, ex, p):
        """From the table into the nest."""
        yield from take(ex, p)
        goal = self.nest()
        turned = lambda: ex.env.kin.top_down(_best_yaw(ex, [goal + [0, 0, 0.12], goal + [0, 0, 0.03]], _turned_like(ex, p, self.dest.yaw) if p.word == "metal block" else _any(ex)))
        yield from put(ex, p, goal[:2], goal[2] + 0.004, turned)

    def start_top(self):
        x, y, z = self.plan_of(self.dest).start
        return self.at(self.dest, (x, y, z + 0.018))

    def is_down(self):
        return self.scene.d.qpos[self.joint(self.dest, "start").qposadr[0]] > 0.0045

    def light(self, *names):
        """Materials of the station that shine from now on."""
        m = self.scene.m
        for n in names:
            i = m.material(f"obj{self.placed.index(self.dest)}/{n}").id
            m.mat_emission[i] = 1.0
            m.mat_rgba[i, :3] = np.clip(m.mat_rgba[i, :3] * 2.2, 0, 1)


class Machine(Nest):
    name, kinds, limit = "machine", (5, 9, 14, 15, 15), 700
    WAYS = dict(load=0.34, unload=0.24, put=0.12, close=0.10, open=0.10, start=0.10)

    def build(self, spot, place):
        self.env_height, self.mode = spot.height, str(self.rng.choice(list(self.WAYS), p=list(self.WAYS.values())))
        self.mode = self.form or self.mode
        self.dest = self.stand_on(spot, "machine", 0.205, far=0.60)
        a = str(self.rng.choice(PARTS))
        self.part = self.tray = None
        self.shut_first = self.mode in ("open", "start") or (self.mode == "unload" and self.rng.random() < 0.6)
        if self.mode in ("load", "put"):
            self.part = self.item(a, (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            self.part.xy = self.free(spot, self.part.radius + 0.02)
            self.placed.append(self.part)
        elif self.mode in ("unload", "start") or self.rng.random() < 0.7:
            self.part = self.put_inside(a)
        if self.mode == "unload":
            self.tray = self.item("tray", (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            self.tray.xy = self.free(spot, self.tray.size[:2].min() / 2 + 0.02)
            self.placed.append(self.tray)
        self.target = self.part or self.dest
        self.must_see = [p for p in (self.dest, self.tray, self.part if self.mode in ("load", "put") else None) if p]
        self.say(*dict(load=("load the machine", f"load the {a} into the machine and start it", f"put the {a} in the machine and press start", f"put the {a} in the machine, close it and start it",
                             f"machine the {a}", f"load the {a} and start the machine", f"place the {a} in the machine and start it"),
                       unload=("unload the machine", f"take the {a} out of the machine", f"take the {a} out of the machine and put it on the tray", f"unload the {a}",
                               f"remove the {a} from the machine", f"get the {a} out of the machine", f"put the {a} from the machine on the tray"),
                       put=(f"put the {a} in the machine", f"place the {a} in the machine", f"only put the {a} in the machine", f"put the {a} into the machine"),
                       close=("close the machine", "close the cover of the machine", "shut the machine", "close the cover", "slide the cover shut"),
                       open=("open the machine", "open the cover of the machine", "open the cover", "slide the cover open"),
                       start=("start the machine", "press start", "press the start button", "turn on the machine", "run the machine"))[self.mode])

    def prepare(self, scene):
        self.scene = scene
        scene.d.qpos[self.joint(self.dest, "cover").qposadr[0]] = self.plan_of(self.dest).way if self.shut_first else 0.0

    def begin(self, scene):
        super().begin(scene)
        self.slide, self.running = self.plan_of(self.dest).way, False
        self.lamp = self.plan_of(self.dest).lamp

    def cover(self):
        """0 open, 1 closed."""
        return float(self.scene.d.qpos[self.joint(self.dest, "cover").qposadr[0]]) / self.slide

    def update(self, scene):
        """It only starts with a closed cover. Then the lamp is on."""
        if not self.running and self.is_down() and self.cover() > 0.95:
            self.running = True
            self.light(self.lamp)

    def done(self, scene):
        part = self.part
        free = not scene.touching(self.dest)
        if self.mode in ("load", "start"):
            return self.running and free and (part is None or self.in_nest(part))
        if self.mode == "put":
            return self.in_nest(part) and self.loose(part)
        if self.mode == "unload":
            return scene.touching(part, self.tray) and self.loose(part)
        return (self.cover() > 0.96 if self.mode == "close" else self.cover() < 0.04) and free

    def handle(self, q, side, z=0.0):
        """Beside the handle of the cover when it is at q (0 to 1). side: 1 towards +x of the machine."""
        x, y, h = self.plan_of(self.dest).handle
        return self.at(self.dest, (x - q * self.plan_of(self.dest).way + side, y, h + 0.004 + z))

    def _stops(self, close):
        side, (a, b) = (1, (0.0, 1.0)) if close else (-1, (1.0, 0.0))
        return [self.handle(a, side * 0.05, 0.08), self.handle(a, side * 0.05), self.handle(b, side * 0.012)]

    def points(self):
        out, m, n = [], self.mode, self.nest()
        if m in ("load", "close"):
            out.append((self._stops(True), _both(_yaw_along(self, self.dest.yaw + np.pi / 2), 0.4)))
        if m == "open" or (m == "unload" and self.shut_first):
            out.append((self._stops(False), _both(_yaw_along(self, self.dest.yaw + np.pi / 2), 0.4)))
        if m in ("load", "start"):
            out.append(([self.start_top() + [0, 0, 0.09], self.start_top()], _any(self)))
        if m in ("load", "put", "unload"):
            out.append(([n + [0, 0, 0.12], n + [0, 0, 0.02]], _both(_yaw_along(self, self.dest.yaw + np.pi / 2))))
        return out

    def slide_cover(self, ex, close):
        """Push the handle with closed fingers."""
        way = 1 if close else -1                                           # closing goes towards -x
        yaw = _best_yaw(ex, self._stops(close), _both(_yaw_along(ex, self.dest.yaw + np.pi / 2), 0.4))
        rot, tip = ex.env.kin.top_down(yaw), _tip(ex, yaw)
        begin = self.cover()
        yield from _go(ex, self.handle(begin, way * 0.05, 0.08) + tip, rot, True)
        yield from _go(ex, self.handle(begin, way * 0.05) + tip, rot, True, 0.7)
        for _ in range(110):
            q = self.cover()
            if (q > 0.985) if close else (q < 0.015):
                break
            yield _to(ex, self.handle(q, way * (0.012 - 0.022)) + tip, rot, True, 0.45)
        else:
            raise ex.stuck("the cover does not move")
        yield from _go(ex, self.handle(self.cover(), way * 0.035) + tip, rot, True, 0.6)
        yield from _go(ex, self.handle(self.cover(), way * 0.035, 0.08) + tip, rot, True, 0.9)

    def teach(self, ex):
        m, p = self.mode, self.part
        if m in ("load", "put"):
            yield from self.load(ex, p)
        if m in ("load", "close"):
            yield from self.slide_cover(ex, True)
        if m == "open" or (m == "unload" and self.shut_first):
            yield from self.slide_cover(ex, False)
        if m in ("load", "start"):
            yield from press(ex, self.start_top(), lambda: self.running)
        if m == "unload":
            yield from take(ex, p)
            tray = self.scene.centre(self.tray)
            yield from put(ex, p, tray[:2], tray[2] + 0.004)
        yield from ex._wait(m in ("load", "close", "open", "start"), 12)


class Test(Nest):
    name, kinds, limit = "test", (7, 9, 14, 15, 15), 750

    def build(self, spot, place):
        self.env_height, self.mode = spot.height, str(self.rng.choice(["test", "put", "sort"], p=[0.6, 0.15, 0.25]))
        self.mode = self.form or self.mode
        self.good, a = bool(self.rng.random() < 0.5), str(self.rng.choice(PARTS))
        self.dest = self.stand_on(spot, "tester", 0.145)
        self.bins = {}
        if self.mode != "put":
            for c in ("green", "red"):
                self.bins[c] = self.stand_on(spot, f"{c} bin", 0.105)
        if self.mode == "sort":
            self.part = self.put_inside(a)
        else:
            self.part = self.item(a, (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            self.part.xy = self.free(spot, self.part.radius + 0.02)
            self.placed.append(self.part)
        self.target = self.part
        self.must_see = [self.dest, *self.bins.values()] + ([self.part] if self.mode != "sort" else [])
        self.say(*dict(test=(f"test the {a}", f"test the {a} and put it in the right box", f"check the {a}", f"check the {a} and sort it",
                             f"test the {a} and sort it", f"put the {a} in the tester, press the button and sort it", f"test if the {a} is good"),
                       put=(f"put the {a} in the tester", f"place the {a} in the tester", f"put the {a} into the tester", f"only put the {a} in the tester"),
                       sort=(f"put the {a} in the right box", "sort the part by the lamp", f"sort the {a}", f"sort the {a} by the lamp", f"put the {a} in the box of the same colour as the lamp"))[self.mode])

    def begin(self, scene):
        super().begin(scene)
        self.wait, self.shown = -1, False
        self.lamps = self.plan_of(self.dest).lamps
        if self.mode == "sort":
            self.show()

    def show(self):
        self.shown = True
        self.light(self.lamps["green" if self.good else "red"])

    def update(self, scene):
        """The result comes a little after the button was pressed, and only with a part inside."""
        if self.wait < 0 and self.is_down() and self.in_nest(self.part):
            self.wait = 12
        elif self.wait > 0:
            self.wait -= 1
            if self.wait == 0 and not self.shown:
                self.show()

    def in_bin(self, p, b):
        s = self.scene
        v = s.rotation(b).T @ (s.centre(p) - s.d.xpos[b.body]) / self.k
        return abs(v[0]) < fixtures.SMALL[0] / 2 and abs(v[1]) < fixtures.SMALL[1] / 2 and s.z_range(p)[0] < s.z_range(b)[0] + 0.035 * self.k

    def done(self, scene):
        if self.mode == "put":
            return self.in_nest(self.part) and self.loose(self.part)
        return self.shown and self.in_bin(self.part, self.bins["green" if self.good else "red"]) and self.loose(self.part)

    def points(self):
        n, s = self.nest(), self.scene
        out = [([n + [0, 0, 0.12], n + [0, 0, 0.02]], _both(_yaw_along(self, self.dest.yaw + np.pi / 2)))]
        if self.mode == "test":
            out.append(([self.start_top() + [0, 0, 0.09], self.start_top()], _any(self)))
        return out + [([[*s.centre(b)[:2], s.z_range(b)[1] + 0.10], [*s.centre(b)[:2], s.z_range(b)[1]]], _any(self)) for b in self.bins.values()]

    def teach(self, ex):
        s, p = self.scene, self.part
        if self.mode != "sort":
            yield from self.load(ex, p)
        if self.mode == "test":
            yield from press(ex, self.start_top(), lambda: self.is_down() or self.wait >= 0)
            for _ in range(40):
                if self.shown:
                    break
                yield from ex._wait(False, 1)
            else:
                raise ex.stuck("no result")
            yield from ex._wait(False, 2)
        if self.mode != "put":
            yield from take(ex, p)
            b = self.bins["green" if self.good else "red"]
            at = s.centre(b)
            yaws = _turned_like(ex, p, b.yaw) if p.word == "metal block" else _any(ex)
            rot = ex.env.kin.top_down(_best_yaw(ex, [[*at[:2], s.z_range(b)[1] + 0.09]], yaws))
            yield from put(ex, p, at[:2], s.z_range(b)[0] + 0.018, rot)
        yield from ex._wait(False, 10)


class Kit(Case):
    name, kinds, limit = "kit", (6, 7, 9, 14, 15), 750
    WORDS = ("bolt", "gear", "bearing", "hex nut", "battery", "shaft", "tape roll")

    def build(self, spot, place):
        n = int(self.rng.choice([1, 2, 3], p=[0.2, 0.4, 0.4]))
        words = [str(w) for w in self.rng.permutation(self.WORDS)[:n + int(self.rng.integers(1, 3))]]
        self.dest = self.stand_on(spot, "kit tray", 0.128)
        self.parts = []
        for i, w in enumerate(words):
            p = self.item(w, (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            try:
                p.xy = self.free(spot, p.radius + 0.02, gap=0.05)
            except NoRoom:
                if i < n:
                    raise
                continue
            self.placed.append(p)
            if i < n:
                self.parts.append(p)
        self.target, self.must_see = self.parts[0], [self.dest, *self.parts]
        names = [f"one {w}" for w in words[:n]]
        self.wrong = [p for p in self.placed[1 + n:]]
        text = names[0] if n == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        self.say(f"put {text} in the tray", f"put {text} in the kit tray", f"make a kit with {text}", f"place {text} in the tray", f"fill the tray with {text}", f"pack a kit with {text}", f"prepare a kit with {text}", f"i need {text} in the tray")

    def cell(self, i):
        u, v = [(-1, 1), (1, 1), (-1, -1), (1, -1)][i]
        return self.at(self.dest, (u * fixtures.KIT / 2, v * fixtures.KIT / 2, 0.004))

    def cell_of(self, p):
        s = self.scene
        d = [np.linalg.norm(s.centre(p)[:2] - self.cell(i)[:2]) for i in range(4)]
        i = int(np.argmin(d))
        return i if d[i] < 0.030 * self.k and s.z_range(p)[0] < self.cell(0)[2] + 0.010 else None

    def done(self, scene):
        cells = [self.cell_of(p) for p in self.parts]
        return None not in cells and len(set(cells)) == len(cells) and all(self.loose(p) for p in self.parts) and all(self.cell_of(p) is None for p in self.wrong)

    def points(self):
        return [([self.cell(i) + [0, 0, 0.12], self.cell(i) + [0, 0, 0.03]], _any(self)) for i in range(4)]

    def teach(self, ex):
        s = self.scene
        for p in self.parts:
            self.target = p
            yield from take(ex, p)
            full = [self.cell_of(q) for q in self.placed if q is not self.dest and q is not p]
            i = min((i for i in range(4) if i not in full), key=lambda i: np.linalg.norm(self.cell(i)[:2] - s.spot.base[:2]) * (-1))
            c = self.cell(i)
            yaw = _yaw_along(ex, self.dest.yaw + np.pi / 4 * (1 if i in (1, 2) else -1))        # along the diagonal there is room for the fingers
            rot = ex.env.kin.top_down(_best_yaw(ex, [c + [0, 0, 0.12], c + [0, 0, 0.03]], _both(yaw)))
            yield from put(ex, p, c[:2], c[2] + 0.004, rot)
        yield from ex._wait(False, 10)


class Rack(Case):
    name, kinds, limit = "rack", (10, 11, 12, 14), 600

    def build(self, spot, place):
        self.dest = self.stand_on(spot, "rack", 0.125)
        holes, mid = np.array(self.plan_of(self.dest).holes), self.dest.item.centre * self.k
        c, s = np.cos(self.dest.yaw), np.sin(self.dest.yaw)
        self.empty = [int(i) for i in self.rng.permutation(6)]
        for _ in range(int(self.rng.integers(0, 4))):                       # some are there already
            i = self.empty.pop()
            x, y = holes[i, :2] * self.k - mid[:2]
            q = self.item("sample tube", self.dest.xy + [c * x - s * y, s * x + c * y], self.rng.uniform(-np.pi, np.pi), z=spot.height + 0.006 * self.k)
            q.room = 0.0
        n = int(self.rng.choice([1, 2], p=[0.55, 0.45]))
        self.tubes = []
        for _ in range(n):
            p = self.item("sample tube", (0, 0), self.rng.uniform(-np.pi, np.pi))
            self.placed.pop()
            p.xy = self.free(spot, 0.045, gap=0.05)
            self.placed.append(p)
            self.tubes.append(p)
        self.target, self.must_see = self.tubes[0], [self.dest, *self.tubes]
        self.say(*(("put the tube in the rack", "put the sample tube in the rack", "place the tube in the rack", "put the tube into the rack", "pick up the tube and put it in the rack") if n == 1 else ("put the tubes in the rack", "put the sample tubes in the rack", "put all tubes in the rack", "place the tubes in the rack", "fill the rack with the tubes", "put both tubes in the rack")))

    def hole(self, i):
        return self.at(self.dest, self.plan_of(self.dest).holes[i])

    def in_rack(self, p):
        s = self.scene
        return min(np.linalg.norm(s.centre(p)[:2] - self.hole(i)[:2]) for i in range(6)) < 0.010 and s.z_range(p)[0] < self.hole(0)[2] - 0.6 * fixtures.RACK[2] * self.k and s.tilt(p) < 12

    def done(self, scene):
        return all(self.in_rack(p) and self.loose(p) for p in self.tubes)

    def points(self):
        return [([self.hole(i) + [0, 0, 0.19], self.hole(i) + [0, 0, 0.05]], _any(self)) for i in (0, 2, 3, 5)]

    def teach(self, ex):
        s = self.scene
        for p in self.tubes:
            self.target = p
            yield from take(ex, p, s.z_range(p)[1] - 0.022)
            others = [s.centre(q)[:2] for q in self.placed if q is not p and q is not self.dest]
            free = [i for i in range(6) if all(np.linalg.norm(o - self.hole(i)[:2]) > 0.02 for o in others)]
            h = self.hole(max(free, key=lambda i: min([np.linalg.norm(o - self.hole(i)[:2]) for o in others], default=1) - 0.2 * np.linalg.norm(self.hole(i)[:2] - s.spot.base[:2])))
            yaw = _yaw_along(ex, self.dest.yaw + np.pi / 4)
            rot = ex.env.kin.top_down(_best_yaw(ex, [h + [0, 0, 0.17], h + [0, 0, 0.05]], _both(yaw) + _both(yaw + np.pi / 2)))
            yield from put(ex, p, h[:2], h[2] - 0.020 * self.k, rot, exact=0.026)
        yield from ex._wait(False, 10)


class Stack(Case):
    name, kinds, limit = "stack", (6, 8, 8, 14, 15), 700

    def build(self, spot, place):
        self.dest = self.stand_on(spot, "pallet", 0.145)
        most = 2 if self.env.kind.on_table else 3
        n, number = int(self.rng.integers(1, most + 1)), int(self.rng.integers(100))
        self.boxes = []
        for _ in range(n):
            p = self.item("cardboard box", (0, 0), self.rng.uniform(-np.pi, np.pi), number=number)
            self.placed.pop()
            p.xy = self.free(spot, p.radius + 0.02, gap=0.04)
            self.placed.append(p)
            self.boxes.append(p)
        self.target, self.must_see = self.boxes[0], [self.dest, *self.boxes]
        self.say(*(("put the box on the pallet", "put the cardboard box on the pallet", "place the box on the pallet", "load the box on the pallet") if n == 1 else
                   ("stack the boxes on the pallet", "stack the boxes", "put the boxes on the pallet", "load the pallet", "pile up the boxes on the pallet", "build a stack with the boxes on the pallet")))

    def done(self, scene):
        """One on the pallet and each of the others on one that is lower."""
        order = sorted(self.boxes, key=lambda p: scene.z_range(p)[0])
        good = abs(scene.z_range(order[0])[0] - scene.z_range(self.dest)[1]) < 0.012
        for a, b in zip(order, order[1:]):
            good &= abs(scene.z_range(b)[0] - scene.z_range(a)[1]) < 0.012 and np.linalg.norm(scene.centre(a)[:2] - scene.centre(b)[:2]) < 0.03
        return good and np.linalg.norm(scene.centre(order[0])[:2] - scene.centre(self.dest)[:2]) < 0.09 and all(self.loose(p) and scene.tilt(p) < 8 for p in self.boxes)

    def points(self):
        c = self.scene.centre(self.dest)
        high = len(self.boxes) * self.boxes[0].size[2]
        return [([c + [0, 0, high + 0.06], c + [0, 0, 0.04]], _both(_yaw_along(self, self.dest.yaw + np.pi / 2)))]

    def teach(self, ex):
        s = self.scene
        first, at = None, s.centre(self.dest)
        for p in self.boxes:
            self.target = p
            yield from take(ex, p)
            low = s.z_range(first or self.dest)[1]
            goal = (s.centre(first) if first else at)[:2]
            turned = lambda p=p, goal=goal, low=low: ex.env.kin.top_down(_best_yaw(ex, [[*goal, low + 0.11], [*goal, low + 0.04]], _turned_like(ex, p, self.dest.yaw)))
            yield from put(ex, p, goal, low + 0.004, turned, up=0.07)
            first = p
        yield from ex._wait(False, 10)


class Feed(Line):
    """The other way round: from the box to the belt."""
    name, limit = "feed", 700
    kind_inside = ""

    def already(self):
        return int(self.rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))

    def build(self, spot, place):
        super().build(spot, place)
        gone = [p for p in self.row if p.xy[0] > -0.55 * self.belt["k"]]    # the belt is empty in front of the arm
        self.row = [p for p in self.row if not any(p is q for q in gone)]
        self.placed = [p for p in self.placed if not any(p is q for q in gone)]
        self.stops, a = False, MANY.get(self.word, self.word + ("es" if self.word.endswith("x") else "s"))
        n = len(self.inside)
        self.target, self.must_see = self.inside[0], [self.dest, *self.inside]
        self.say(*((f"put the {self.word} on the belt", f"put the {self.word} from the box on the belt", f"place the {self.word} on the belt", f"feed the {self.word} to the line") if n == 1 else (f"put the {a} on the belt", f"put all {a} from the box on the belt", f"feed the {a} to the line", f"unpack the {a} onto the belt", f"load the belt with the {a}", f"empty the box onto the belt")))

    def begin(self, scene):
        super().begin(scene)
        self.row = self.row + self.inside                                   # they go through the tunnels too

    def wanted(self):
        return []

    def done(self, scene):
        return all(self.on_belt(p) and not scene.touching(p) for p in self.inside)

    def points(self):
        return [q for q in super().points() if True] + [([[*self.slot(i), self.box_at[2] + 0.03]], _any(self)) for i in range(4)]

    def teach(self, ex):
        s, b, k = self.scene, self.belt, self.belt["k"]
        for p in self.inside:
            if self.on_belt(p):
                continue
            self.target = p
            yield from take(ex, p, rise=0.14)
            yaw = _yaw_along(ex, 0.0)
            rot = ex.env.kin.top_down(_best_yaw(ex, [[0, b["y"], b["top"] + 0.10], [0, b["y"], b["top"] + 0.03]], _both(yaw)))
            # It waits above the belt, where the cameras see what comes. Waiting above the box looked the same for ever, and the policy never went on.
            now = _set_hand(ex)
            hang = now[2] - s.z_range(p)[0]
            high = max([s.z_range(q)[1] for q in self.placed if q is not p and getattr(q, "z", None) is None] + [b["top"]]) + hang + 0.03
            yield from _go(ex, np.array([*now[:2], max(now[2], high)]), ex.env.ctrl.rot.copy(), True, 0.9)
            yield from _go(ex, np.array([0.0, b["y"], max(now[2], high)]), rot, True)
            yield from _go(ex, np.array([0.0, b["y"], b["top"] + hang + 0.08]), rot, True, 0.8)
            for _ in range(110):                                            # a place on the belt with nothing coming
                x = np.array([s.centre(q)[0] for q in self.row if self.on_belt(q)])
                if not len(x) or np.abs(x + self.fast * 0.8).min() > 0.07 * k + 0.5 * p.size[:2].max():
                    break
                yield from ex._wait(True, 1)
            else:
                raise ex.stuck("no free place on the belt")
            beside, mistakes, ex.beside, ex.mistakes = ex.beside, ex.mistakes, 0.0, 0       # down at once, the place is free only now
            try:
                yield from put(ex, p, np.array([0.0, b["y"]]), b["top"] + 0.006, rot)
            finally:
                ex.beside, ex.mistakes = beside, mistakes
        yield from ex._wait(False, 10)


CASES = {c.name: c for c in (Pack, Sort, Fit, Battery, Valve, Button, Toolbox, Machine, Test, Kit, Rack, Stack, Feed)}
SHARE = dict(pack=0.13, sort=0.10, fit=0.07, battery=0.08, valve=0.05, button=0.04, toolbox=0.05, machine=0.12, test=0.10, kit=0.08, rack=0.07, stack=0.05, feed=0.06)
NOT_FOR = {"so101": ("toolbox", "battery", "machine", "rack", "feed")}     # this arm is too small for some and not exact enough for others


def can(arm: str) -> list[str]:
    return [c for c in CASES if c not in NOT_FOR.get(arm, ())]


def rooms(case, arm_on_table: bool, split: str) -> list[int]:
    """case: its class."""
    if case.line:
        return [r for r in places.lines(arm_on_table) if assets.room_split(r) == split]
    return [100 * k + i for k in case.kinds for i in range(1, 31) if assets.room_split(100 * k + i) == split]


def line_spot(kind, place, rng) -> Spot:
    """Where the arm stands at a moving line."""
    b = place.belt
    x, y = place.arm[0] + rng.uniform(-0.03, 0.03) * b["k"], place.arm[1]
    ground = place.box[2] if kind.on_table else 0.0
    z = ground + kind.on_table if kind.on_table else b["top"] - 0.05 + rng.uniform(-0.12, 0.05)
    u, v = np.meshgrid(np.arange(-0.4, 0.41, 0.04) * b["k"], np.arange(-0.4, 0.41, 0.1) * b["wide"])
    cells = np.stack([u.ravel(), b["y"] + v.ravel()], 1)
    return Spot(np.array([x, y, z]), np.pi / 2, b["top"], ground, cells, np.full(len(cells), 0.05))
