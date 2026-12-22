"""Scripted demonstrator. It may look at the simulator's true object positions; the policy never does."""
import numpy as np

from ita_sim.env import HouseEnv
from ita_sim.robot import MAX_MOVE, MAX_TURN, rotvec
from ita_sim.tasks import LIFT

UP = np.array([0, 0, 1.0])


class Stuck(RuntimeError):
    pass


class Expert:
    """miss: chance to grasp wrongly on purpose first, then notice it and try again."""

    def __init__(self, env: HouseEnv, speed: float = 1.0, miss: float = 0.0, rng=None):
        self.env, self.speed = env, speed
        self.rng = rng if rng is not None else np.random.default_rng()
        self.miss = bool(self.rng.random() < miss)
        self.free = False             # True while the hand moves with nothing close to it
        self.learn = True             # False while it does something wrong on purpose

    # ---- small moves
    def _go(self, pos, rot, grip, speed=1.0, limit=90):
        """Straight line to a hand pose in the base frame."""
        c = self.env.ctrl
        best, stall = np.inf, 0
        for _ in range(limit):
            e, w = pos - c.pos, rotvec(rot @ c.rot.T)
            far = np.linalg.norm(e) + 0.1 * np.linalg.norm(w)
            real = np.linalg.norm(pos - self.env.arm.state().pos)
            if far < 0.004 and real < 0.012:
                return
            stall = 0 if far < best - 5e-4 else stall + 1
            best = min(best, far)
            if stall > 12:
                if real < 0.02:
                    return
                raise Stuck(f"hand stays {100 * real:.1f} cm away")
            v = e / MAX_MOVE
            v *= min(1.0, speed * self.speed / max(np.linalg.norm(v), 1e-9))
            yield np.r_[v, np.clip(w / MAX_TURN, -0.6, 0.6), 1.0 if grip else -1.0]
        raise Stuck("too slow")

    def _wait(self, grip, n):
        for _ in range(n):
            yield np.r_[np.zeros(6), 1.0 if grip else -1.0]

    # ---- where to hold the object
    def _grasp(self, p):
        """Hand position (world) and finger direction (angle in the base frame)."""
        s, kin = self.env.scene, self.env.kin
        centre, (low, high) = s.centre(p), s.z_range(p)
        R = s.R_base.T @ s.rotation(p)
        turn = np.arctan2(R[1, 0], R[0, 0])
        c = self.env.ctrl.rot[:, kin.close_axis]
        now = np.arctan2(c[1], c[0])
        sx, sy = p.size[:2]
        if max(sx, sy) > 1.15 * min(sx, sy):                       # fingers across the narrow side
            first = turn + (0 if sx < sy else np.pi / 2)
            yaws = [y for y in (first + k * np.pi for k in range(-3, 4)) if abs(y - now) <= np.pi * 0.75]
        else:
            yaws = [now + a for a in np.radians([0, 25, -25, 50, -50])]
        others = [s.centre(o)[:2] for o in s.placed if o is not p]
        best = None
        for y in yaws:
            for side in ((1, -1) if p.kind.grasp == "rim" else (0,)):
                d = s.R_base @ np.array([np.cos(y), np.sin(y), 0])
                at = centre + side * d * (min(sx, sy) / 2 - 0.004)
                z = max(low + 0.015, high - p.kind.grab)
                near = min([np.linalg.norm(o - at[:2]) for o in others], default=1.0)
                reach = np.linalg.norm(s.to_base(at)[:2])
                score = 0.4 * abs(y - now) + 3 * max(0, 0.15 - near) + 2 * max(0, reach - 0.6)
                if best is None or score < best[0]:
                    best = (score, np.array([at[0], at[1], z]), y)
        return best[1], best[2]

    def _drop_point(self):
        """Middle of the place where the object should end up, and the height of its bottom."""
        s, t = self.env.scene, self.env.task
        if t.relation == "next to":
            t.dest.xy = s.centre(t.dest)[:2]
            free = self.env.free_next_to(s.placed, s.spot)
            if not len(free):
                raise Stuck("no free place next to it")
            r = np.linalg.norm(free - s.spot.base[:2], axis=1)
            return free[np.argmin(np.abs(r - 0.5))], s.spot.height + 0.008
        high = s.z_range(t.dest)[1]
        return s.centre(t.dest)[:2], high - 0.02 if t.relation == "in" else high + 0.005

    # ---- a mistake and how to come back from it
    def _above(self, grasp):
        over = grasp.copy()
        over[2] = max(grasp[2] + 0.10, max(self.env.scene.z_range(p)[1] for p in self.env.scene.placed) + 0.03)
        return over

    def _miss(self, p):
        """Close the fingers beside or above the object, or in the middle of a mug; then open and go up again.

        Only the way back is meant to be learned. It starts when the fingers have closed, because from then on the
        robot can see that they hold nothing.
        """
        s, rng = self.env.scene, self.rng
        grasp, yaw = self._grasp(p)
        rot, wrong = self.env.kin.top_down(yaw), grasp.copy()
        ways = ["beside", "beside", "high"] + ["middle"] * 3 * (p.kind.grasp == "rim")
        way = str(rng.choice(ways))
        if way == "beside":
            a = rng.uniform(-np.pi, np.pi)
            wrong[:2] += rng.uniform(0.02, 0.06) * np.array([np.cos(a), np.sin(a)])
        elif way == "high":
            wrong[:2] += rng.normal(0, 0.008, 2)
            wrong[2] = s.z_range(p)[1] + rng.uniform(0.005, 0.05)
        else:
            wrong[:2] = s.centre(p)[:2] + rng.normal(0, 0.005, 2)
        self.learn = False
        try:
            yield from self._go(s.to_base(wrong), rot, False, speed=0.6)
        except Stuck:                                              # the fingers stand on the object: also a miss
            pass
        yield from self._wait(True, int(rng.integers(5, 9)))
        self.learn = True
        d = s.to_base(s.centre(p)) - self.env.arm.state().pos
        if s.touching(p) and np.linalg.norm(d[:2]) < 0.02 and way != "middle":
            raise Stuck("wanted to miss but holds it")
        yield from self._wait(False, 2)
        hand = s.spot.base + s.R_base @ self.env.ctrl.pos
        hand[2] = self._above(self._grasp(p)[0])[2]
        yield from self._go(s.to_base(hand), rot, False, speed=0.8)
        if s.tilt(p) > 15:
            raise Stuck("the object fell over")

    # ---- the whole task
    def actions(self):
        env, s, t = self.env, self.env.scene, self.env.task
        base = s.to_base
        grasp, yaw = self._grasp(t.target)
        rot = env.kin.top_down(yaw)
        self.free = True
        yield from self._go(base(self._above(grasp)), rot, False)
        self.free = False
        if self.miss:
            yield from self._miss(t.target)
            grasp, yaw = self._grasp(t.target)
            rot = env.kin.top_down(yaw)
            self.free = True
            yield from self._go(base(self._above(grasp)), rot, False)
            self.free = False
        grasp, yaw = self._grasp(t.target)                         # look again: it may have moved a little
        rot = env.kin.top_down(yaw)
        yield from self._go(base(grasp), rot, False, speed=0.6)
        yield from self._wait(True, 5)                             # shorter than one look of the policy (8 steps)
        if t.skill == "pick":
            up = grasp + 0.14 * UP
            yield from self._go(base(up), rot, True, speed=0.7)
            low = LIFT + 0.03 - (s.z_range(t.target)[0] - t.start_z)
            if 0 < low < 0.15:                                     # it hangs lower than it stood
                yield from self._go(base(up + low * UP), rot, True, speed=0.7)
            yield from self._wait(True, env.cfg.hold_steps + 3)
            return
        others = max(s.z_range(p)[1] for p in s.placed if p is not t.target)
        hang = grasp[2] - s.z_range(t.target)[0]                   # how far the object hangs below the hand
        lift = grasp.copy()
        lift[2] = max(grasp[2] + 0.08, others + hang + 0.04)
        yield from self._go(base(lift), rot, True, speed=0.7)
        if not s.touching(t.target):
            raise Stuck("object slipped")
        xy, bottom = self._drop_point()
        hand = s.spot.base + s.R_base @ env.ctrl.pos
        shift = hand[:2] - s.centre(t.target)[:2]
        hang = hand[2] - s.z_range(t.target)[0]
        put = np.array([*(xy + shift), bottom + hang])
        self.free = True
        yield from self._go(base([*put[:2], lift[2]]), rot, True, speed=0.8)
        self.free = False
        yield from self._go(base(put), rot, True, speed=0.5)
        yield from self._wait(False, 5)
        yield from self._go(base(put + 0.12 * UP), rot, False, speed=0.8)
        yield from self._wait(False, env.cfg.hold_steps + 5)

    def run(self, on_step=None, push=None) -> dict:
        """Play the task.

        push(action, free) may change the action that is executed, to disturb the robot.
        on_step(obs, action, executed) is called before every action with what the robot saw.
        """
        env, info, why = self.env, dict(success=False, hits=0, steps=0), ""
        obs = env.observe() if on_step else None
        try:
            for a in self.actions():
                x = push(a, self.free) if push else a
                if on_step:
                    on_step(obs, a, x)
                obs, done, info = env.step(x)
                if done:
                    break
        except Stuck as e:
            why = str(e)
        return dict(info, why=why or ("" if info["success"] else "goal not reached"))
