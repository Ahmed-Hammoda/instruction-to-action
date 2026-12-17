"""The robot side of the demo app (simulator + the final model + auto-correct). Started by scripts/app_live.py; it
talks to the window through stdin (JSON commands, one per line) and stdout (binary messages), so it is not run by hand.

stdout protocol: first the 4 bytes b"ITA1", then messages  type (1 byte) + length (4 bytes, big endian) + payload
    b"T" JSON event   {"kind": "msg" | "busy" | "scene" | "task" | "examples" | "cameras" | "ready", ...}
    b"M" JPEG         the big picture (camera chosen in the window, rendered at --view-size)
    b"W" JPEG         the wrist camera (updated when the policy looks, twice per 8-step plan)
Everything printed by the libraries goes to stderr (the window saves it to outputs/app_live.log).
"""

import argparse
import ctypes
import json
import os
import queue
import struct
import sys
import threading
import time

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)     # no multi-GB core dump if MuJoCo/EGL crashes
os.environ.setdefault("MUJOCO_GL", "egl")
# WSL draws OpenGL through Windows (Mesa D3D12) on the DEFAULT adapter, which on this laptop is the Intel chip; the
# RTX 3050 is ~2x faster. Only the app: the evaluations keep their setting (their pictures are the reported ones).
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

_PROTO = os.fdopen(os.dup(1), "wb")                 # the real stdout is only for the protocol ...
os.dup2(2, 1)                                       # ... every print of the libraries goes to stderr
sys.stdout = sys.stderr

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from types import SimpleNamespace  # noqa: E402

# Step 36: the camera helper in the app = the minimal 3-rule version of the ablation (B: carry above the place,
# "is it in the hand?" check with re-grasp, release help) - 67.2 % on the held-out new combinations.
os.environ.setdefault("ITA_GUIDE_PARTS", "place,held,release")

from ita.data.skills import plan  # noqa: E402
from ita.eval.rollout import advance_plan  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90"]   # preference order
SUITE_NAMES = {"libero_goal": "LIBERO-Goal", "libero_spatial": "LIBERO-Spatial", "libero_object": "LIBERO-Object",
               "libero_10": "LIBERO-Long", "libero_90": "LIBERO-90"}
CAMERAS = [("frontview", "Front"), ("agentview", "Model's camera"), ("sideview", "Side"), ("birdview", "Top")]
CONTROL_HZ = 20
HORIZON = 1000                 # robosuite stops accepting actions after this many steps since the last reset


class Robot:
    def __init__(self, args):
        self.args = args
        self.jobs: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.cam = args.camera
        self.busy_now = True
        self.wrist = None

    # ------------------------------------------------------------------ messages to the window
    def send(self, kind: bytes, payload: bytes) -> None:
        with self.lock:
            _PROTO.write(kind + struct.pack(">I", len(payload)) + payload)
            _PROTO.flush()

    def event(self, kind: str, **kw) -> None:
        self.send(b"T", json.dumps({"kind": kind, **kw}).encode())

    def say(self, text: str, tag: str = "robot") -> None:
        self.event("msg", tag=tag, text=text)

    def busy(self, on: bool) -> None:
        self.busy_now = on
        self.event("busy", on=on)

    @staticmethod
    def jpeg(im: np.ndarray, quality: int = 92) -> bytes:
        return cv2.imencode(".jpg", np.ascontiguousarray(im[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1] \
            .tobytes()

    def picture(self, wrist: np.ndarray | None = None) -> None:
        """Render the big picture now (true orientation) and send it, plus the wrist picture if a new one came."""
        s = self.args.view_size
        im = self.sim.env.env.sim.render(camera_name=self.cam, width=s, height=s)[::-1]
        self.send(b"M", self.jpeg(im))
        if wrist is not None:
            self.send(b"W", self.jpeg(wrist))

    def picture_now(self) -> None:
        w = self.sim.obs.get("robot0_eye_in_hand_image") if self.sim.obs is not None else None
        self.picture(None if w is None else np.ascontiguousarray(w[::-1]))

    # ------------------------------------------------------------------ commands from the window
    def read_commands(self) -> None:
        for line in sys.stdin.buffer:
            try:                                      # a bad message must never stop the listening
                c = json.loads(line)
                args = c.get("args", [])
                if c["cmd"] == "stop":
                    self.stop_flag.set()
                elif c["cmd"] == "camera":
                    self.cam = args[0]                # the window sends {"cmd": "camera", "args": [name]}
                    if not self.busy_now:
                        self.jobs.put(("refresh",))
                else:
                    self.jobs.put((c["cmd"], *args))
            except Exception as e:                    # noqa: BLE001
                print(f"[app_robot] ignored command {line!r}: {e}", file=sys.stderr, flush=True)
        os._exit(0)                                   # the window was closed

    def serve(self) -> None:
        threading.Thread(target=self.read_commands, daemon=True).start()
        try:
            self.setup()
        except Exception as e:                                       # noqa: BLE001
            self.say(f"Could not start: {e}", "error")
            raise
        while True:
            job = self.jobs.get()
            self.stop_flag.clear()
            if job[0] != "refresh":
                self.busy(True)
            try:
                getattr(self, "do_" + job[0])(*job[1:])
            except Exception as e:                                   # noqa: BLE001
                self.say(f"Error: {e}", "error")
            if job[0] != "refresh":
                self.busy(False)

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        import mujoco
        from libero.libero import benchmark

        from ita.data.embed import sim_task_names
        from ita.data.language import InstructionMatcher
        from ita.eval.rollout import MAX_STEPS, LearnedPolicy
        from ita.eval.sim import LiberoSim

        self.busy(True)
        cfg = load_config()
        self.say("Loading the model and the auto-correct ...", "info")
        self.policy = LearnedPolicy(self.args.ckpt, cfg["data"]["cache_dir"],
                                    execute_steps=cfg["eval"]["execute_steps"])
        self.matcher = InstructionMatcher(cfg["data"]["cache_dir"])
        self.max_steps = MAX_STEPS
        self.bench = {s: benchmark.get_benchmark_dict()[s]() for s in SUITES}
        self.names = {s: sim_task_names(s) for s in SUITES}

        # every known instruction -> the simulator tasks that use it (suite, task id)
        self.where: dict[str, list[tuple[str, int]]] = {}
        for s in SUITES:
            for t, n in enumerate(self.names[s]):
                self.where.setdefault(n.strip().lower(), []).append((s, t))
        self.allowed = [k for k, t in enumerate(self.matcher.texts[:, 0]) if str(t).strip().lower() in self.where]
        self.trained = {str(t).strip().lower() for t in self.matcher.texts[:, 0]}   # instructions with demos
        self.rooms = self.make_rooms()
        self.room_of = {st: r["id"] for r in self.rooms for st in r["tasks"]}
        self.event("rooms", rooms=[[r["id"], r["name"], len(r["commands"])] for r in self.rooms])

        self.say("Building the kitchen ...", "info")
        self.sim = LiberoSim(flip=cfg["eval"]["flip_sim_images"])
        self.suite, self.task, self.init = self.args.suite, self.args.task, self.args.init_state
        self.sim.load(self.suite, self.task)
        self.instruction = self.names[self.suite][self.task]
        self.hist = self.sim.reset(self.init)
        self.since_reset = 0
        m = self.sim.mj_model
        have = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)}
        self.event("cameras", cameras=[[c, label] for c, label in CAMERAS if c in have], current=self.cam)
        self.picture_now()
        self.policy.act([self.hist], [self.instruction])            # warm-up: the first command is not slower
        self.scene_changed()
        self.say(f"Ready. {len(self.trained)} commands in {len(self.rooms)} rooms. Pick a room on the left, click a "
                 "command or type your own: typos and your own wording are fine, I'll tell you what I understood.")
        self.busy(False)
        self.event("ready")

    def make_rooms(self) -> list[dict]:
        """Group the 130 simulator tasks by the room (scene) they are played in."""
        rooms = [{"id": "goal", "name": "Main kitchen", "tasks": [("libero_goal", t) for t in range(10)]},
                 {"id": "spatial", "name": "Bowl table", "tasks": [("libero_spatial", t) for t in range(10)]},
                 {"id": "object", "name": "Grocery corner", "tasks": [("libero_object", t) for t in range(10)]}]
        scenes: dict[str, list] = {}
        for s in ("libero_90", "libero_10"):
            for t in range(self.bench[s].n_tasks):
                a, b = self.bench[s].get_task(t).name.split("_SCENE", 1)
                scenes.setdefault(f"{a}_SCENE{b.split('_')[0]}", []).append((s, t))
        kind = {"KITCHEN": (0, "Kitchen"), "LIVING_ROOM": (1, "Living room"), "STUDY": (2, "Study")}
        for key in sorted(scenes, key=lambda k: (kind[k.split("_SCENE")[0]][0], int(k.split("_SCENE")[1]))):
            k, n = key.split("_SCENE")
            rooms.append({"id": key, "name": f"{kind[k][1]} {n}", "tasks": scenes[key]})
        for r in rooms:
            seen: list[str] = []
            for s, t in r["tasks"]:
                if self.names[s][t] not in seen:
                    seen.append(self.names[s][t])
            r["commands"] = seen
        return rooms

    def room(self) -> dict:
        rid = self.room_of[(self.suite, self.task)]
        return next(r for r in self.rooms if r["id"] == rid)

    def caption(self) -> str:
        return f"{self.room()['name']} · {SUITE_NAMES[self.suite]} task {self.task} · start position {self.init % 50}"

    def scene_changed(self) -> None:
        r = self.room()
        self.event("scene", text=self.caption())
        self.event("room", id=r["id"], name=r["name"],
                   commands=[[c, c.strip().lower() in self.trained] for c in r["commands"]])

    # ------------------------------------------------------------------ jobs
    def do_refresh(self) -> None:
        self.picture_now()

    def do_room(self, rid: str) -> None:
        r = next(x for x in self.rooms if x["id"] == rid)
        if self.room_of[(self.suite, self.task)] == rid:
            return
        self.event("overlay", text=f"Moving to the {r['name'].lower()} ...")
        self.suite, self.task = r["tasks"][0]
        self.sim.load(self.suite, self.task)
        self.hist, self.since_reset = self.sim.reset(self.init), 0
        self.picture_now()
        self.scene_changed()
        self.say(f"Now in the {r['name'].lower()}: {len(r['commands'])} command"
                 f"{'s' if len(r['commands']) > 1 else ''} here. Click one on the left, or type it.", "info")

    def do_command(self, text: str, keep: bool, exact: bool = False) -> None:
        if exact:                                   # "Exact words": no auto-correct, the model gets the sentence as typed
            instr = " ".join(text.strip().lower().split())
            self.say(f'Exact words, no auto-correct: "{instr}"', "robot")
            if instr in self.where:
                self.say("This sentence is a LIBERO task " + ("that was NEVER in the training data (no demos)."
                         if instr not in self.trained else "(trained)."), "info")
                self.run_task(instr, keep)
            else:
                self.say("Not a LIBERO task, so there is no automatic success test: the robot tries it in this scene. "
                         "Watch and judge yourself (Stop ends it).", "info")
                self.run_free(instr, keep)
            return
        norm = " ".join(text.strip().lower().split())
        r = self.matcher.match(text, self.allowed)
        steps = plan(norm) if norm not in self.where else None
        # Step 35: a NEW object -> place combination (it parses into pick + place skills, and the closest known task
        # moves another object or to another place) runs as skills, exactly as in the held-out test. A rewording of a
        # known task (same skills) still goes to the trained task below.
        if steps and len(steps) >= 2 and (not r["known"] or plan(r["instruction"]) != steps):
            self.say(f'New combination (never trained): "{norm}"\nI run it as skills: ' + "  →  ".join(steps), "robot")
            self.run_free(norm, keep, skills=steps)
            return
        if not r["known"]:
            self.say(f"Sorry, I can't do that: it isn't one of the tasks I know.\n"
                     f"(closest: \"{r['instruction']}\", similarity {r['score']:.2f}, I need 0.80)", "refuse")
            return
        instr = r["instruction"]
        fixed = r["corrected"] != " ".join(text.strip().lower().split())
        self.say(f'I understood: "{instr}"', "robot")
        self.say(f"confidence {r['score']:.2f}" + (f' · after spelling fix: "{r["corrected"]}"' if fixed else ""),
                 "info")
        self.run_task(instr, keep)

    def start_position(self, keep: bool, limit: int) -> None:
        if keep and self.since_reset + limit <= HORIZON:
            self.hist = self.sim.observe_now()
        else:
            if keep:
                self.say("The simulator needs a reset now (1000-step limit): starting from a fresh position.", "info")
            self.hist, self.since_reset = self.sim.reset(self.init), 0
        self.picture_now()
        self.event("scene", text=self.caption())

    def resolve(self, skills: list[str]) -> tuple[str, str, str] | None:
        """Step 36: which object / place of THIS scene the 2 skill sentences mean, from the words, e.g.
        ("pick up the cream cheese", "place it on the stove") -> ("cream_cheese_1", "flat_stove_1_cook_region", "on").
        Uses the object / place word tables of scripts/21_compose_candidates.py. None if missing or ambiguous."""
        import importlib.util
        if not hasattr(self, "_words21"):
            spec = importlib.util.spec_from_file_location("c21", str(PROJECT_ROOT / "scripts" / "21_compose_candidates.py"))
            self._words21 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self._words21)
        W = self._words21
        if len(skills) != 2 or not skills[0].startswith("pick up the ") or not skills[1].startswith("place it "):
            return None
        what, where = skills[0][len("pick up the "):], skills[1][len("place it "):]
        E = self.sim.env.env
        objs = [o for o in E.objects_dict if W.OBJECTS.get(W.typ(o)) == what]
        tgts = [(n, *W.target_info(n)) for n in list(E.objects_dict) + list(E.object_sites_dict) if W.target_info(n)]
        tgts = [(n, pred) for n, pred, phrase in tgts if phrase == where]
        if len(objs) != 1 or len(tgts) != 1:
            return None
        return objs[0], tgts[0][0], tgts[0][1]

    def run_free(self, instr: str, keep: bool, skills: list[str] | None = None) -> None:
        """A sentence that is no LIBERO task: run it in the current scene.
        skills (Step 35): run it as ["pick up X", "place it Y"] with the switch rule of the held-out test
        (ita.eval.rollout.advance_plan), exactly as the final model was evaluated.
        Step 36: if the object and the place are found in this scene, the 3-rule camera helper runs as in the test
        (67.2 % on the held-out new combinations) and a success test for "X on / in Y" is used; otherwise LIBERO's
        success test is switched off and you judge yourself."""
        self.instruction = instr
        self.event("task", text=instr)
        limit = self.max_steps.get(self.suite, 300)
        self.start_position(keep, limit)
        env = self.sim.env.env
        names = self.resolve(skills) if skills else None
        saved = (env.parsed_problem["goal_state"], self.sim.goal_key)
        guide = names
        if names is not None:
            obj, tgt, pred = names
            self.sim.set_custom_goal([[pred, obj, tgt]])
            if "caddy" in tgt:          # as in the evaluation: the model places into compartments itself (the
                guide = None            # helper's low release lands on the narrow walls)
                self.say(f"Success test ON (object = {obj}, place = {tgt}); camera helper not used for compartments",
                         "info")
            else:
                self.say(f"Camera helper ON: object = {obj}, place = {tgt}", "info")
        else:
            env._check_success = lambda: False          # the episode only ends by the time limit or Stop
            if skills:
                self.say("Camera helper OFF (object or place not found / not unique in this scene). No automatic "
                         "success test: watch and judge yourself (Stop ends it).", "info")
        try:
            self.execute(limit, judge=names is None, skills=skills, guide=guide)
        finally:
            env.parsed_problem["goal_state"], self.sim.goal_key = saved
            if names is None:
                del env._check_success

    def run_task(self, instr: str, keep: bool) -> None:
        suite, task = self.pick_place(self.where[instr.strip().lower()])
        if (suite, task) != (self.suite, self.task):
            if suite == self.suite and self.same_scene(suite, task):
                # same room: only the success test changes. In the main kitchen the objects also stay where they are
                # (swap test, EXPERIMENTS.md: command B from task A's start = 95.6 %); in the other rooms each task
                # needs its own start (e.g. a drawer that must be open, or the bowl that must be on the cookie box)
                self.sim.set_goal(suite, task, use_its_starts=suite != "libero_goal")
                self.suite, self.task = suite, task
            else:
                rid = self.room_of[(suite, task)]
                name = next(r["name"] for r in self.rooms if r["id"] == rid)
                if rid == self.room_of[(self.suite, self.task)]:      # same room, other objects (grocery corner)
                    self.say(f"Setting up the {name.lower()} for this command (it uses other objects).", "info")
                    self.event("overlay", text="Setting up the objects ...")
                else:
                    self.say(f"This command is played in another room: moving to the {name.lower()}.", "info")
                    self.event("overlay", text=f"Moving to the {name.lower()} ...")
                self.sim.load(suite, task)
                self.suite, self.task, keep = suite, task, False
            self.scene_changed()
        self.instruction = instr
        self.event("task", text=instr)
        limit = self.max_steps.get(suite, 300)
        self.start_position(keep, limit)
        self.execute(limit)

    def pick_place(self, places: list[tuple[str, int]]) -> tuple[str, int]:
        """Prefer a task that runs in the scene already on screen (no rebuild); else the first suite listed."""
        for s, t in places:
            if (s, t) == (self.suite, self.task) or (s == self.suite and self.same_scene(s, t)):
                return s, t
        return places[0]

    def same_scene(self, suite: str, task: int) -> bool:
        """Same suite and EXACTLY the same objects and fixtures as the scene that is built (sim.key). Same number of
        objects is not enough: the grocery tasks (LIBERO-Object) each have 7 objects but different groceries, and
        loading one task's start positions into another's scene mixes the groceries up."""
        try:
            if suite != self.sim.key[0]:
                return False
            a, b = self.parsed(*self.sim.key), self.parsed(suite, task)
            return a["objects"] == b["objects"] and a["fixtures"] == b["fixtures"] and \
                self.sim.can_set_goal(suite, task)
        except Exception:                                            # noqa: BLE001
            return False

    def parsed(self, suite: str, task: int) -> dict:
        if not hasattr(self, "_parsed"):
            self._parsed = {}
        if (suite, task) not in self._parsed:
            self._parsed[(suite, task)] = self.sim._parse(self.sim._task(suite, task)[2])
        return self._parsed[(suite, task)]

    def execute(self, limit: int, judge: bool = False, skills: list[str] | None = None,
                guide: tuple[str, str, str] | None = None) -> None:
        steps, t0 = 0, time.time()
        ep = SimpleNamespace(extra={"plan": skills}, steps=0) if skills else None
        if ep is not None:
            self.instruction = skills[0]
            self.event("task", text=f"{skills[0]}   (skill 1 of {len(skills)})")
        dt = 1.0 / (CONTROL_HZ * self.args.speed)
        tick = {"t": time.time()}
        count = {"n": 0}

        def on_step():
            wait = dt - (time.time() - tick["t"])
            if wait > 0:
                time.sleep(wait)
            tick["t"] = time.time()

        def helper_step():                                  # Step 36: draw the helper's own moves live
            count["n"] += 1
            if count["n"] % max(1, self.args.frame_every) == 0:
                self.picture(None)
            on_step()

        g = None
        if guide is not None and ep is not None:            # Step 36: the 3-rule camera helper (place, held, release)
            obj, tgt, _ = guide
            ref = self.sim.scan()["objects"].get(obj)
            self.sim.guide_held, self.sim.guide_held_z0 = obj, (ref[3] if ref and len(ref) > 3 else None)
            g = {"obj": obj, "place": tgt, "n_place": 0, "retries": 0, "goal": None, "hover": None}
            self.sim.on_guide_step = helper_step

        def helper(r2: dict) -> bool:
            nonlocal steps
            self.hist = r2["hist"]
            steps += r2["steps"]
            return bool(r2["done"])

        def near_goal() -> bool:
            p = self.sim.obs["robot0_eef_pos"]
            return g["goal"] is not None and np.linalg.norm(p[:2] - np.asarray(g["goal"][:2])) < 0.03 \
                and p[2] < g["goal"][2] + 0.03

        try:
            while steps < limit and not self.stop_flag.is_set():
                actions = self.policy.act([self.hist], [self.instruction])[0]
                if g is not None and ep.extra.get("phase", 0) >= 1 and g["n_place"] >= 1 and actions[0, 6] > 0 \
                        and near_goal():                    # rule 3: right above the place but wants to carry it away
                    hand = self.sim.obs["robot0_eef_pos"]
                    k = int(np.argmax(actions[:, 6] <= 0)) if (actions[:, 6] <= 0).any() else len(actions)
                    end = hand[:2] + actions[:k, :2].sum(0) * 0.05
                    if np.linalg.norm(end - np.asarray(g["goal"][:2])) > 0.06:
                        self.say("helper: releasing it here (right above the place)", "info")
                        if helper(self.sim.release()):
                            break
                        continue
                r = self.sim.step(actions, display=self.picture, display_every=self.args.frame_every, on_step=on_step)
                steps += r["steps"]
                if ep is not None and r.get("state") is not None:          # skills: switch pick -> place like the test
                    ep.steps, before = steps, ep.extra.get("phase", 0)
                    advance_plan(ep, actions, r["state"])
                    ph = ep.extra.get("phase", 0)
                    if ph != before:
                        self.instruction = skills[ph]
                        self.event("task", text=f"{skills[ph]}   (skill {ph + 1} of {len(skills)})")
                        self.say(f"→ next skill: {skills[ph]}", "info")
                if r["done"]:
                    break
                self.hist = r["hist"]
                if g is None or ep.extra.get("phase", 0) < 1:
                    continue
                if g["n_place"] == 0:                       # rules 1 + 2: in the hand? then carry it above the place
                    r2 = self.sim.guide(g["place"], "place")
                    if r2.get("not_held"):
                        g["retries"] += 1
                        for k2 in ("phase", "grasp_z", "grasp_step", "last_z"):
                            ep.extra.pop(k2, None)
                        self.instruction = skills[0]
                        self.event("task", text=f"{skills[0]}   (again)")
                        self.say("helper: it is not in the hand, grasping again", "info")
                        if helper(r2) or (g["retries"] <= 3 and helper(self.sim.guide(g["obj"], "pick"))):
                            break
                        continue
                    self.say("helper: carrying it above the place", "info")
                    g["n_place"], g["goal"], g["hover"] = 1, r2.get("goal"), None
                    if helper(r2):
                        break
                    continue
                if actions[-1, 6] > 0 and near_goal():      # rule 3: holding right above the place, hesitating
                    g["hover"] = steps if g["hover"] is None else g["hover"]
                    if steps - g["hover"] >= 24:
                        self.say("helper: releasing it (it hesitated above the place)", "info")
                        g["hover"] = None
                        if helper(self.sim.release()):
                            break
                else:
                    g["hover"] = None
        finally:
            self.sim.on_guide_step = None
        if self.sim.success() and not self.stop_flag.is_set() and not judge:
            self.since_reset += steps
            self.say(f"Done ✔  in {steps / CONTROL_HZ:.1f} s", "ok")
            return
        self.since_reset += steps
        if self.stop_flag.is_set():
            self.say("Stopped.", "info")
        elif judge:
            self.say(f"Finished ({steps / CONTROL_HZ:.0f} s). No automatic success test for this command: "
                     "did it do it?", "robot")
        else:
            self.say(f"Failed ✘  (time limit {limit / CONTROL_HZ:.0f} s). Try again, or press New start.", "fail")

    def do_reset(self, next_start: bool) -> None:
        if next_start:
            self.init += 1
        self.hist, self.since_reset = self.sim.reset(self.init), 0
        self.picture_now()
        self.event("scene", text=self.caption())
        self.say(f"Scene reset (start position {self.init % 50}).", "info")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Final model (Step 35, 16 Dec): ONE network = 0.3 x Phase 5 + 0.7 x v4a (weight averaging); 85.25 % on the 40
    # tasks, 89.8 % LIBERO-90, 37.2 % on held-out new object -> place combinations. Phase 5: regression_lang_all90.
    p.add_argument("--ckpt", default=str(PROJECT_ROOT / "outputs" / "regression_avg_v4a_a70" / "best.pt"))
    p.add_argument("--suite", default="libero_goal", help="scene shown at start")
    p.add_argument("--task", type=int, default=0, help="task whose scene is shown at start")
    p.add_argument("--init-state", type=int, default=0, help="which of the 50 fixed start positions")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast")
    p.add_argument("--frame-every", type=int, default=1, help="draw every n-th step (2 = faster on slow GPUs)")
    p.add_argument("--view-size", type=int, default=720, help="size of the big picture in pixels")
    p.add_argument("--camera", default="frontview")
    args = p.parse_args()
    _PROTO.write(b"ITA1")
    _PROTO.flush()
    Robot(args).serve()


if __name__ == "__main__":
    main()
