"""One LIBERO simulator driven chunk by chunk: used by the live demo (scripts/run_live.py) and, through the
worker processes of ita/eval/rollout.py, by the success-rate evaluation. Both must run the robot the SAME way.

    sim = LiberoSim()
    sim.load("libero_goal", task_id)            # builds the MuJoCo scene of that task
    hist = sim.reset(init_index)                # fixed LIBERO start state + 10 no-op settle steps
    r = sim.step(actions_8x7)                   # executes the chunk -> {"hist", "done", "steps", "state"}
    sim.set_goal("libero_goal", other_task_id)  # same scene, other instruction: only the success test changes

Speed (measured in WSL): rendering one 256x256 camera costs ~35 ms, the physics of a step ~1.5 ms. The policy
only looks at the last 2 frames of each chunk, so the cameras are off during the other steps and those 2 frames
are rendered on demand (`_get_observations(force_update=True)`; identical to an always-on run, checked).
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np

from ita.eval.rollout import NOOP, SETTLE_STEPS, obs_to_frame, obs_to_state


class LiberoSim:
    def __init__(self, flip: bool = True, image_size: int = 256):
        os.environ.setdefault("MUJOCO_GL", "egl")
        with contextlib.redirect_stdout(io.StringIO()):
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
            from libero.libero.envs.bddl_utils import robosuite_parse_problem
        self._benchmark, self._path, self._Env, self._parse = benchmark, get_libero_path, OffScreenRenderEnv, \
            robosuite_parse_problem
        self.flip, self.size = flip, image_size
        self.env, self.key, self.init_states, self.obs, self.cams = None, None, None, None, []
        self.goal_key = None
        self.watched, self.watch_hit = {}, set()    # task id -> goal predicates; ids whose goal was ever reached

    # ------------------------------------------------------------------ tasks
    def _task(self, suite: str, task_id: int):
        s = self._benchmark.get_benchmark_dict()[suite]()
        t = s.get_task(task_id)
        return s, t, os.path.join(self._path("bddl_files"), t.problem_folder, t.bddl_file)

    def load(self, suite: str, task_id: int) -> None:
        """Build the scene of a task (kept if it is already loaded)."""
        if self.key == (suite, task_id):
            return
        if self.env is not None:
            self.env.close()
        s, _, bddl = self._task(suite, task_id)
        # hard_reset=False: reset() rewinds the same MuJoCo model. The default rebuilds it every episode and
        # leaks ~50-100 MB each time (measured). It also keeps the live viewer attached to the same model.
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = self._Env(bddl_file_name=bddl, camera_heights=self.size, camera_widths=self.size,
                                 hard_reset=False)
        self.env.seed(0)
        self.init_states, self.key, self.goal_key = s.get_task_init_states(task_id), (suite, task_id), (suite, task_id)
        self.cams = [n for n in self.env.env._observables if n.endswith("_image")]

    def load_bddl(self, path: str) -> None:
        """Step 34: build a scene from a BDDL file of our own (a LIBERO scene with extra objects,
        scripts/25_augment_scenes.py). No fixed start states: use env.reset() (LIBERO's random placement)."""
        if self.key == ("bddl", path):
            return
        if self.env is not None:
            self.env.close()
        self.env, self.key = None, None                      # a scene that fails to build leaves no broken env behind
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = self._Env(bddl_file_name=path, camera_heights=self.size, camera_widths=self.size,
                                 hard_reset=False)
        self.env.seed(0)
        self.init_states, self.key, self.goal_key = None, ("bddl", path), ("bddl", path)
        self.cams = [n for n in self.env.env._observables if n.endswith("_image")]

    def can_set_goal(self, suite: str, task_id: int) -> bool:
        """True if the other task's goal only mentions objects that exist in the loaded scene."""
        goal = self._parse(self._task(suite, task_id)[2])["goal_state"]
        names = set(self.env.env.object_states_dict)
        return all(n in names for g in goal for n in g[1:])

    def set_goal(self, suite: str, task_id: int, use_its_starts: bool = True) -> None:
        """Same scene, new instruction: replace the goal predicates that LIBERO's success test checks.
        use_its_starts: also use the new task's own 50 start positions (possible when both tasks have the same
        simulator state layout, as in LIBERO-Goal), so a reset gives exactly the starts used in the evaluation.
        The instruction-swap test (scripts/09_language_tests.py) keeps the OLD task's starts instead."""
        s, _, bddl = self._task(suite, task_id)
        p = self._parse(bddl)
        self.env.env.parsed_problem["goal_state"] = p["goal_state"]
        self.env.env.parsed_problem["language_instruction"] = p["language_instruction"]
        states = s.get_task_init_states(task_id)
        if use_its_starts and len(states[0]) == len(self.env.env.sim.get_state().flatten()):
            self.init_states = states
        self.goal_key = (suite, task_id)

    def set_custom_goal(self, goal_state: list) -> None:
        """A success test that no LIBERO task has, written as BDDL predicates on the loaded scene, e.g.
        [["on", "wine_bottle_1", "flat_stove_1_cook_region"]] (composition test, scripts/19_compose_test.py).
        Scene and start positions stay those of the loaded task."""
        names = set(self.env.env.object_states_dict)
        missing = [n for g in goal_state for n in g[1:] if n not in names]
        assert not missing, f"not in this scene: {missing}"
        self.env.env.parsed_problem["goal_state"] = [list(g) for g in goal_state]
        self.goal_key = ("custom", repr(goal_state))

    def track(self, name: str | None) -> None:
        """Step 34: record how high this object rises during the episode (was it really picked up, not just a closed
        gripper?). Call after reset(); step() then reports "obj_lift" (metres above its start height)."""
        self.track_name, self.track_z0, self.track_max = name, None, None
        if name and name in self.env.env.objects_dict:
            bid = self.env.env.sim.model.body_name2id(self.env.env.objects_dict[name].root_body)
            self.track_bid = bid
            self.track_z0 = self.track_max = float(self.env.env.sim.data.body_xpos[bid][2])

    def _track_step(self) -> None:
        if getattr(self, "track_z0", None) is not None:
            self.track_max = max(self.track_max, float(self.env.env.sim.data.body_xpos[self.track_bid][2]))

    def goal_of(self, suite: str, task_id: int) -> list:
        return self._parse(self._task(suite, task_id)[2])["goal_state"]

    def watch(self, suite: str, task_ids: list[int]) -> None:
        """Also check, after every step, whether the goals of these tasks are reached (which task did the
        robot actually do?). The episode still ends only on the current goal (set_goal)."""
        self.watched = {t: self.goal_of(suite, t) for t in task_ids}
        self.watch_hit = set()

    def _check_watched(self) -> None:
        for t, goal in self.watched.items():
            if t not in self.watch_hit and all(self.env.env._eval_predicate(g) for g in goal):
                self.watch_hit.add(t)

    @property
    def mj_model(self):
        return self.env.env.sim.model._model

    @property
    def mj_data(self):
        return self.env.env.sim.data._data

    # ------------------------------------------------------------------ cameras
    def _cameras(self, on: bool) -> None:
        for name in self.cams:
            self.env.env._observables[name].set_enabled(on)

    def _observe(self) -> dict:
        self._cameras(True)
        return self.env.env._get_observations(force_update=True)

    # ------------------------------------------------------------------ episode
    def reset(self, init_index: int) -> list[dict]:
        """Start state `init_index` of the loaded task, settle, return the padded 2-frame history."""
        self._cameras(True)
        self.env.reset()
        self.obs = self.env.set_init_state(self.init_states[init_index % len(self.init_states)])
        for _ in range(SETTLE_STEPS):
            self.obs, _, _, _ = self.env.step(NOOP.tolist())
        fr = obs_to_frame(self.obs, self.flip)
        self.watch_hit = set()
        return [fr, fr]

    def observe_now(self) -> list[dict]:
        """2-frame history from the CURRENT state (to continue without a reset), padded with itself."""
        self.obs = self._observe()
        fr = obs_to_frame(self.obs, self.flip)
        return [fr, fr]

    def success(self) -> bool:
        return bool(self.env.env._check_success())

    def step(self, actions, frames: list | None = None, on_step=None, display=None, display_every: int = 1) -> dict:
        """Execute a chunk of raw actions (k, 7). Stops early on success.
        frames: if a list, every frame (scene | wrist, upright) is appended to it (videos).
        display: the live app's hook, called as display(wrist or None) every `display_every` steps; the app renders
            its own big picture there (any camera, any size). The wrist picture (true orientation) is only passed
            with the 2 frames the policy needs, so nothing extra is rendered for it. The actions are unchanged.
        on_step: called after every control step (the live viewer syncs its window there)."""
        k = len(actions)
        done, n, prev = False, 0, self.obs
        for i, a in enumerate(actions):
            self._cameras(frames is not None)
            prev = self.obs
            self.obs, _, done, _ = self.env.step(np.asarray(a, dtype=np.float64).tolist())
            n += 1
            if self.watched:
                self._check_watched()
            self._track_step()
            if frames is None and not done and i >= k - 2:
                self.obs = self._observe()                 # the 2 frames the policy will look at
            if frames is not None:
                fr = obs_to_frame(self.obs, self.flip)
                frames.append(np.concatenate([fr["scene"], fr["wrist"]], axis=1))
            if display is not None:
                w = self.obs.get("robot0_eye_in_hand_image")
                if w is not None or i % display_every == 0 or done:
                    display(None if w is None else np.ascontiguousarray(w[::-1]))
            if on_step is not None:
                on_step()
            if done:
                break
        lift = (self.track_max - self.track_z0) if getattr(self, "track_z0", None) is not None else None
        if done and "agentview_image" not in self.obs:
            return {"hist": None, "done": True, "steps": n, "state": obs_to_state(self.obs),
                    "watch_hit": sorted(self.watch_hit), "obj_lift": lift}
        return {"hist": [obs_to_frame(prev, self.flip), obs_to_frame(self.obs, self.flip)],
                "done": bool(done), "steps": n, "state": obs_to_state(self.obs), "watch_hit": sorted(self.watch_hit),
                "obj_lift": lift}

    def scan(self) -> dict:
        """Step 36: one camera picture -> (x, y, z_top) of every movable object (for 'is the policy heading for
        another object?'), from the front camera only."""
        from ita.eval.perception import camera_look, locate
        E = self.env.env
        look = camera_look(E)
        out = {}
        from ita.eval.perception import object_points
        for n in E.objects_dict:
            p = locate(E, look, n)
            if p is not None:
                pts = object_points(look, n)
                out[n] = p.tolist() + [float(np.percentile(pts[:, 2], 5))]   # x, y, top, bottom
        return {"objects": out}

    def held_check(self, name: str | None = None, z0: float | None = None) -> dict:
        """Step 36: camera only - is `name` still in the hand? Held = its pixels are within 6 cm (x, y) of the hand AND
        its top is > 2 cm above its top before the grasp (z0, from the first camera look). If the camera sees (almost)
        none of it (hidden by the gripper), it counts as held: no false alarm."""
        from ita.eval.perception import camera_look
        import mujoco
        name = name or getattr(self, "guide_held", None)
        z0 = z0 if z0 is not None else getattr(self, "guide_held_z0", None)
        if name is None:
            return {"held": True, "visible": False}
        E = self.env.env
        look = camera_look(E)
        M = look["model"]
        bid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, name + "_main")
        pts = look["points"][look["root"] == bid] if bid >= 0 else np.zeros((0, 3))
        if len(pts) < 15:
            return {"held": True, "visible": False}
        hand = self.obs["robot0_eef_pos"]
        # nearest visible part of the object (not its centre: a long book is held at one end)
        near = np.min(np.linalg.norm(pts[:, :2] - hand[:2], axis=1)) < 0.04
        # lifted = its BOTTOM is higher than before the grasp (z0 = bottom from the first look); the top of a tall box
        # is partly hidden behind the gripper, the bottom is not
        lifted = z0 is None or np.percentile(pts[:, 2], 5) > z0 + 0.015
        return {"held": bool(near and lifted), "visible": True}

    def _carry(self, bot, waypoints: list, R, grip: float, out: dict, check_every: int = 8) -> str:
        """Drive through waypoints [(target, tol, max_steps)]; while carrying (grip closed) check the object with the
        camera every `check_every` steps. Returns "reached", "slipped" or "timeout"."""
        for target, tol, max_steps in waypoints:
            used = 0
            while used < max_steps:
                n0 = len(out["actions"])
                if bot.move(target, R, grip, out, tol=tol, max_steps=min(check_every, max_steps - used)):
                    break
                used += max(1, len(out["actions"]) - n0)
                if grip > 0 and not self.held_check()["held"]:
                    return "slipped"
            else:
                return "timeout"
            if grip > 0 and not self.held_check()["held"]:
                return "slipped"
        return "reached"

    def guide(self, name: str, mode: str, frames: list | None = None, hover: float = 0.08,
              carry: float = 0.20) -> dict:
        """Step 36 (position guidance, after ReGuide, arXiv 2609.38616): fix WHERE, keep HOW.
        The front camera locates `name` (colour + depth + object mask, ita/eval/perception.py: no simulator positions)
        and the arm is driven ABOVE it; then the learned policy takes over for the grasp / the release.
            mode "pick":  gripper open, hand `hover` m above the object's top
            mode "place": gripper closed (holding), hand at least `carry` m above the place's surface, the held object
                          centred over it (hand-object offset also seen by the camera)
        Path: up to a safe height first, then across, then down (no sweeping through objects).
        Returns the new 2-frame history, the steps used, the located position and success (None if not visible)."""
        from ita.data.scripted import ScriptedPickPlace, quat_to_mat
        from ita.eval.perception import camera_look, locate
        from ita.eval.rollout import guide_parts
        P = guide_parts()
        E = self.env.env
        look = camera_look(E)
        pos = locate(E, look, name)
        if pos is None:
            return {"hist": self.observe_now(), "steps": 0, "pos": None, "done": self.success(),
                    "state": obs_to_state(self.obs)}
        # (a slower carry, speed 0.35, was tried: fewer slips but timeouts in the 220-step Spatial suite -> not used)
        bot = ScriptedPickPlace(self, record=frames is not None)
        out = {"frames": [], "states": [], "actions": []}
        p = self.obs["robot0_eef_pos"].copy()
        R = quat_to_mat(self.obs["robot0_eef_quat"])
        grip = -1.0 if mode == "pick" else 1.0
        if mode == "pick":
            goal = np.array([pos[0], pos[1], pos[2] + hover])
            from ita.eval.perception import object_shape
            from ita.data.scripted import rot_z
            shp = object_shape(look, name) if not any(k in name for k in ScriptedPickPlace.HOLLOW) else None
            if shp is not None and shp[1] >= 1.3 and "turn" in P:   # a box: fingers across its short side
                yaw_c = np.arctan2(R[1, 1], R[0, 1]) - np.pi / 2   # current turn of the gripper
                d = (shp[0] - yaw_c + np.pi / 2) % np.pi - np.pi / 2   # symmetric gripper: smallest turn
                R = rot_z(d) @ R
        else:
            held = getattr(self, "guide_held", None)                    # object in the hand (pick target)
            off, below = np.zeros(2), None
            if held is not None:                                         # the camera also sees the held object
                import mujoco
                M = look["model"]
                bid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, held + "_main")
                pts = look["points"][look["root"] == bid] if bid >= 0 else np.zeros((0, 3))
                z0 = getattr(self, "guide_held_z0", None)                # its top height before the grasp (scan)
                if len(pts) >= 15:
                    hp = np.median(pts[:, :2], axis=0)
                    near = np.min(np.linalg.norm(pts[:, :2] - p[:2], axis=1)) < 0.04   # nearest part, not centre
                    lifted = z0 is None or np.percentile(pts[:, 2], 5) > z0 + 0.015     # bottom rose (see held_check)
                    if near and not lifted and "lift" in P:              # gripped but not lifted yet (fix a):
                        bot.move(p + np.array([0, 0, 0.05]), R, 1.0, out, tol=0.01, max_steps=25)   # lift, keep closed
                        look = camera_look(E)
                        pts = look["points"][look["root"] == bid]
                        p = self.obs["robot0_eef_pos"].copy()
                        if len(pts) >= 15:
                            hp = np.median(pts[:, :2], axis=0)
                            near = np.min(np.linalg.norm(pts[:, :2] - p[:2], axis=1)) < 0.04
                            lifted = z0 is None or np.percentile(pts[:, 2], 5) > z0 + 0.015
                    if not (near and lifted) and "held" in P:            # not in the hand: do not carry air
                        if frames is not None:
                            frames.extend(np.concatenate([f["scene"], f["wrist"]], axis=1) for f in out["frames"])
                        return {"hist": self.observe_now(), "steps": len(out["actions"]), "pos": pos.tolist(),
                                "not_held": True, "done": self.success(), "state": obs_to_state(self.obs)}
                    if near and lifted:                                  # (without the held check: only if held)
                        off = p[:2] - hp
                        below = p[2] - np.percentile(pts[:, 2], 5)      # hand height above the object's bottom
            # low pre-place pose: the held object's bottom ~4 cm above the place's surface (else `carry` m)
            z = pos[2] + below + 0.04 if below is not None and 0.0 < below < 0.35 else pos[2] + carry
            goal = np.array([pos[0] + off[0], pos[1] + off[1], z])
        safe = max(p[2], goal[2] + (0.08 if mode == "place" else 0.02))
        res = self._carry(bot, [(np.array([p[0], p[1], safe]), 0.01, 60),
                                (np.array([goal[0], goal[1], safe]), 0.01, 120),
                                (goal, 0.008, 60)], R, grip, out)
        if frames is not None:
            frames.extend(np.concatenate([f["scene"], f["wrist"]], axis=1) for f in out["frames"])
        r = {"hist": self.observe_now(), "steps": len(out["actions"]), "pos": pos.tolist(), "goal": goal.tolist(),
             "reached": res == "reached", "done": self.success(), "state": obs_to_state(self.obs)}
        if res == "slipped":                       # dropped on the way: tell the caller to pick it up again
            r["not_held"] = True
        return r

    def release(self, frames: list | None = None) -> dict:
        """Step 36 release help: open the gripper where the hand is (the policy hesitated above the place), then lift
        the open hand 6 cm."""
        from ita.data.scripted import ScriptedPickPlace, quat_to_mat
        bot = ScriptedPickPlace(self, record=frames is not None)
        out = {"frames": [], "states": [], "actions": []}
        bot.hold(-1.0, 12, out)
        p = self.obs["robot0_eef_pos"].copy()
        if not self.success():
            bot.move(p + np.array([0, 0, 0.06]), quat_to_mat(self.obs["robot0_eef_quat"]), -1.0, out, tol=0.01,
                     max_steps=20)
        if frames is not None:
            frames.extend(np.concatenate([f["scene"], f["wrist"]], axis=1) for f in out["frames"])
        return {"hist": self.observe_now(), "steps": len(out["actions"]), "done": self.success(),
                "state": obs_to_state(self.obs)}

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
