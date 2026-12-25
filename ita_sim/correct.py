"""Learning from the policy's own mistakes: the policy drives, and when something goes wrong the teacher takes over.

The teacher starts exactly where the policy got into trouble and finishes the task. Only its part is learned, so the
policy sees how to come out of situations that a teacher alone never gets into. A seed is saved only when there was
something to correct (and now and then at any other moment), and when the teacher has finished the task cleanly.
"""
import numpy as np

from ita_sim import lessons, tasks
from ita_sim.env import SceneError
from ita_sim.expert import Expert
from ita_sim.record import Push, on_table, one_step, save_demo
from ita_sim.scene import WRIST_CAM

HOLD = 14                     # in the teacher's part the goal stays true this long, so there are pictures of "finished"
LIMIT = 600                   # steps of a whole task, policy and teacher


class Watch:
    """Looks at the true state of the simulator before every action and says when the teacher should take over."""

    def __init__(self, env, rng):
        self.env, self.rng, self.look = env, rng, Expert(env)
        self.any_time = int(rng.integers(5, 70)) if rng.random() < 0.12 else -1
        self.patience, self.misses_left = int(rng.integers(95, 130)), int(rng.random() < 0.5)
        self.early = rng.random() < 0.4                    # stop it already above a wrong object
        self.had, self.lost, self.empty, self.since, self.shut = False, 0, 0, 0, 0
        self.grip, self.room = 0.0, 0
        self.pending, self.left = "", 0

    def _later(self, why, low, high):
        if not self.pending:
            self.pending, self.left = why, int(self.rng.integers(low, high + 1))

    def why(self) -> str:
        env, s, t = self.env, self.env.scene, self.env.task
        n, k, closed = env.steps, env.kin, env.ctrl.grip > 0.5
        if n == self.any_time:
            return "any time"
        if -env.arm.state().rot[2, k.out_axis] * k.out_sign < np.cos(np.radians(14)):
            return "arm tips over"
        if self.pending:
            self.left -= 1
            if self.left < 0:
                return self.pending
        self.shut = self.shut + 1 if closed else 0
        grip, last = env.arm.state().grip, self.grip
        self.grip = grip
        if closed and (self.shut <= 5 or abs(grip - last) > 0.02):     # the fingers are still on their way, or something slips out
            return ""
        has = self.look.held() if closed else None
        self.room = self.room + 1 if has == "something" else 0
        if has is t.target:
            self.since, self.had = n if not self.had else self.since, True
        elif has == "something":                                        # for one moment that can also be an object that is just losing touch
            if self.room > 4:
                return "took a thing of the room"
        elif has is not None:
            self._later("took the wrong object", 0, 18)
        # closed for a while with nothing between the fingers
        self.empty = self.empty + 1 if closed and has is None else 0
        if self.empty == 2 and not self.had:
            if self.misses_left:
                self.misses_left -= 1
            else:
                self._later("closed on nothing", 0, 6)
        # it had the object, and now the object lies somewhere wrong
        self.lost = self.lost + 1 if self.had and has is None and not env.held else 0
        if self.lost > 7:
            return "lost it or put it down at a wrong place"
        if n - self.since > self.patience:
            return "too slow"
        if self.early and not self.had and not closed and not self.pending:
            hand = s.spot.base + s.R_base @ env.ctrl.pos
            far = [np.linalg.norm(s.centre(p)[:2] - hand[:2]) for p in s.placed]
            i = int(np.argmin(far))
            if s.placed[i] is not t.target and far[i] < 0.03 and hand[2] < s.z_range(s.placed[i])[1] + 0.10 and far[s.placed.index(t.target)] > 0.08:
                self._later("goes to the wrong object", 0, 3)
        return ""


def correct_demo(env, seed: int, root, policy, without=()) -> dict:
    """policy(obs, cameras) -> actions to do before the next look. Returns one line for the list of all seeds."""
    rng, own = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 8])
    env.cfg.max_steps, env.cfg.hold_steps = LIMIT, 5
    kind = own.choice(["", "mix", "turn"], p=[0.35, 0.40, 0.25])
    todo = lessons.plan(seed, env, "turn" if kind == "turn" else "") if kind else None
    words = tuple(todo["words"]) if todo else tasks.balanced_words(rng, env.words, env.can_pick)
    speed = float(rng.uniform(0.7, 1.0))
    room = todo["room"] if todo else int(rng.choice(env.rooms))
    row = dict(seed=seed, words=words, speed=round(speed, 3), room=room, saved=False, corrected=True, **(dict(lesson=todo["lesson"]) if todo else {}))
    if words in without:
        return dict(row, why="kept for tests")
    try:
        obs = lessons.begin(env, seed, todo) if todo else env.reset(seed, room=room, words=words)
    except SceneError:
        return dict(row, why="no scene")
    row.update(on_table(env))
    t, watch, log, why, done, info = env.task, Watch(env, own), [], "", False, {}
    gray = np.full((*env.cfg.image_size, 3), 128, np.uint8)              # pictures of steps that are not learned need no space
    while not (why or done):
        for a in np.asarray(policy(obs, dict(scene=env.camera_info(), wrist=env.camera_info(WRIST_CAM))), np.float32):
            why = watch.why()
            if why or done:
                break
            log.append(one_step(env, dict(obs, scene=gray, wrist=gray), a, a, False))
            obs, done, info = env.step(a)
    row.update(command=t.command, skill=t.skill, relation=t.relation, target=t.target.item.name, dest=t.dest.item.name if t.dest else "",
               steps=len(log), pushes=0, miss=False, late="", hits=0)
    if done and not why:
        return dict(row, why="solved alone" if info["success"] else "not solved, but nothing to correct")
    own_hits, own_steps, expert, push = len(env.hits), len(log), Expert(env, speed, rng=np.random.default_rng([seed, 2])), Push(rng, 0.2)
    env.cfg.hold_steps = HOLD
    r = expert.run(lambda o, a, x: log.append(one_step(env, o, a, x, expert.learn)), push, expert.rescue())
    env.cfg.hold_steps = 5
    row.update(steps=len(log), pushes=push.count, taken_at=own_steps, reason=why, hold=HOLD, hits=len(env.hits) - own_hits)
    if not r["success"] or row["hits"] or not own_steps:
        return dict(row, why=f"teacher: {r['why'] or 'touched something'}")
    return save_demo(env, seed, root, row, log)
