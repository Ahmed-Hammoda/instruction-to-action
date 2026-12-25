"""The version 2 dashboard: choose a room, type an instruction, watch the robot do it live.

Windows: double-click run_app_v2.bat (it starts this program in WSL and opens the page).
By hand:  python scripts/v2_app.py --model outputs/v2_full2/best.pt      then open http://localhost:8765

Three parts: this program serves the page (scripts/v2_app.html, only to this computer) and runs the simulator; the model
runs in a second Python (--brain-python), because it may need another environment. The robot gets exactly what it got
in the tests: two pictures, its own hand state and the sentence. No helper.
"""
import argparse
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Connection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")     # WSL: else it draws on the slow built-in chip
SIZE = (720, 960)                          # height, width of the big picture
FIRST_SEED = 3_000_000                     # demos and tests use lower ones, so every scene here is new
KINDS_OF_ROOM = {0: "Kitchen", 2: "Living room", 3: "Bedroom", 4: "Bathroom"}


# =========================================================================== the model, in its own process
def brain(fd: int, model: str):
    pipe = Connection(fd)
    try:
        have = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
        if all((have / f"models--{n}").exists() for n in ("facebook--dinov2-base", "google--siglip2-base-patch16-256")):
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch

        from ita_policy import Policy
        from ita_policy.agent import Agent, part_to_do
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        policy = Policy.from_file(model, dev)
        agent = Agent(policy, dev)
        pipe.send(dict(head=policy.c.head, million=round(sum(p.numel() for p in policy.parameters()) / 1e6, 1),
                       device=torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"))
    except Exception as e:                                             # noqa: BLE001
        traceback.print_exc()
        pipe.send(dict(error=str(e) or repr(e)))
        return
    while True:
        try:
            obs, cams = pipe.recv()
        except EOFError:                                               # the dashboard was closed
            return
        actions, found, over = agent.act([obs], [cams], over=True)
        pipe.send((part_to_do(actions[0]), found[0], None if over is None else float(over[0])))


# =========================================================================== what the page shows
class Board:
    """The newest state, messages and pictures, for every page that is open."""

    def __init__(self):
        self.lock, self.state, self.log, self.pages, self.last_seen = threading.Lock(), {}, [], set(), None
        self.fresh, self.pictures = threading.Condition(), {}

    def _tell(self, news):
        text = json.dumps(news)                                        # as it is now, not as it is when the page reads it
        for q in self.pages:
            q.put(text)

    def set(self, **kw):
        with self.lock:
            self.state.update(kw)
            self._tell(dict(state=kw))

    def say(self, text, kind="robot"):
        with self.lock:
            self.log = (self.log + [dict(text=text, kind=kind)])[-200:]
            self._tell(dict(log=[self.log[-1]]))

    def show(self, name, image):
        import cv2
        jpg = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        with self.fresh:
            self.pictures[name] = (self.pictures.get(name, (0,))[0] + 1, jpg)
            self.fresh.notify_all()

    def picture(self, name, after, wait=10.0):
        """The newest picture that the page does not have yet, or None after `wait` seconds."""
        with self.fresh:
            if self.fresh.wait_for(lambda: self.pictures.get(name, (0,))[0] > after, wait):
                return self.pictures[name]

    def join(self):
        q = queue.Queue()
        with self.lock:
            q.put(json.dumps(dict(state=self.state, log=self.log, start=True)))
            self.pages.add(q)
        return q

    def leave(self, q):
        with self.lock:
            self.pages.discard(q)
            self.last_seen = time.time()


# =========================================================================== the robot
class Robot:
    def __init__(self, args, board: Board):
        self.args, self.board = args, board
        self.jobs, self.stop, self.busy, self.gate = queue.Queue(), threading.Event(), True, threading.Lock()
        self.view, self.speed, self.aim, self.turn = "free", 1.0, True, [0.0, 0.0, 1.0]
        self.envs, self.env, self.renderer, self.start, self.room = {}, None, None, None, None
        self.made, self.used = None, False                             # how the scene was built; has the robot moved something?
        self.click = self.named = None                                 # a click that waits, and the thing whose name is shown
        self.over = None                       # how sure the model is that the task is done; None: it never learned that
        self.found, self.score = None, {k: [0, 0] for k in ("AA", "AB", "BA", "BB")}       # room, instruction; A = trained
        self.board.set(loading="Starting the simulator and the model", busy=True, view=self.view, speed=self.speed,
                       aim=self.aim, score=self.score)

    # ------------------------------------------------------------------ from the page (any thread)
    def ask(self, cmd, args) -> bool:
        if cmd == "stop":
            self.stop.set()
        elif cmd == "look":                                            # turn, tilt, zoom by the mouse
            t = self.turn
            t[0], t[1], t[2] = t[0] + float(args[0]), t[1] + float(args[1]), min(4.0, max(0.3, t[2] * float(args[2])))
            self.redraw()
        elif cmd == "view" and args[0] in ("free", "robot", "top"):
            self.view = args[0]
            self.turn[:] = [0.0, 0.0, 1.0]
            self.board.set(view=self.view)
            self.redraw()
        elif cmd == "name":                                            # a click: 0 to 1 from the left, 0 to 1 from the top
            self.click = float(args[0]), float(args[1])
            self.redraw()
        elif cmd == "speed":
            self.speed = min(8.0, max(0.25, float(args[0])))
            self.board.set(speed=self.speed)
        elif cmd == "aim":
            self.aim = bool(args[0])
            self.board.set(aim=self.aim)
            self.redraw()
        elif cmd in ("room", "scene", "again", "instruction"):
            with self.gate:
                if self.busy:
                    return False
                self.busy = True
            self.stop.clear()
            self.board.set(busy=True)
            self.jobs.put((cmd, args))
        else:
            raise ValueError(cmd)
        return True

    def redraw(self):
        if not self.busy and self.jobs.empty():
            self.jobs.put(("draw", []))

    # ------------------------------------------------------------------ the one thread that uses the simulator
    def work(self):
        try:
            self.set_up()
        except Exception as e:                                         # noqa: BLE001
            traceback.print_exc()
            self.board.set(loading=f"Could not start: {e}", failed=True)
            return
        while True:
            self.busy = False
            self.board.set(busy=False, wait="")
            while True:
                cmd, args = self.jobs.get()
                try:
                    getattr(self, "do_" + cmd)(*args)
                except Exception as e:                                 # noqa: BLE001
                    traceback.print_exc()
                    self.board.say(f"Something went wrong: {e}", "error")
                if cmd != "draw":
                    break

    def set_up(self):
        ours, theirs = socket.socketpair()
        python = os.path.expanduser(self.args.brain_python or sys.executable)
        self.brain_process = subprocess.Popen([python, str(ROOT / "scripts/v2_app.py"), "--brain", str(theirs.fileno()),
                                               "--model", str(self.args.model)], pass_fds=[theirs.fileno()], cwd=ROOT)
        theirs.close()
        self.brain = Connection(ours.detach())
        from ita_sim import assets
        self.trained = set(assets.list_rooms("train"))
        rooms = sorted((self.trained | set(assets.list_rooms("val"))) - assets.TOO_SMALL)      # the "test" rooms stay unseen until the final test
        if not rooms:
            raise FileNotFoundError("no rooms found, see scripts/v2_fetch_assets.py")
        self.board.set(rooms=[dict(id=r, group=KINDS_OF_ROOM[r // 100], number=r % 100, new=r not in self.trained) for r in rooms])
        self.build(self.args.room if self.args.room in rooms else rooms[0])
        self.board.set(loading="Loading the model")
        info = self.answer()
        if "error" in info:
            raise RuntimeError(info["error"])
        self.think()                                                   # the first time is slow, so do it now
        self.found = None
        self.board.set(loading="", model=info)
        self.board.say("Ready. Choose a room and type an instruction, for example: put the apple on the plate.", "info")

    def house(self, room, words=()):
        """A simulator for this room. New rooms also get new object models, as in the test, when there are any."""
        from ita_sim import EnvConfig, HouseEnv
        split = "train" if room in self.trained else "val"
        for objects in (["train"] if split == "train" else ["test", "train"]):
            if (split, objects) not in self.envs:
                self.envs[split, objects] = HouseEnv(EnvConfig(split=split, object_split=objects, images=False))
            env = self.envs[split, objects]
            if not words or (words[0] in env.can_pick and (not words[1] or words[1] in env.words)):
                return env
        raise ValueError("no model of this object")

    def build(self, room, words=None):
        """A new scene in this room, with the objects for this task if there is one. False when that is impossible."""
        import numpy as np

        from ita_policy.held_out import choose_words
        from ita_sim import SceneError
        self.close_view()
        if self.env:
            self.env.close()
        env = self.house(room, words or ())
        for _ in range(4):
            seed = FIRST_SEED + int.from_bytes(os.urandom(4), "big") % 10**8
            some = words or choose_words(np.random.default_rng(seed), env.words, env.can_pick)
            try:
                env.reset(seed, room=room, words=some, tries=8)
            except SceneError as e:
                print(e, flush=True)
                continue
            self.made = room, some, seed
            self.take(env, room)
            return True
        return False

    def build_or_stay(self, room, words=None) -> bool:
        """Like build, but when it is impossible the scene from before comes back just as it was."""
        import mujoco
        import numpy as np
        old, s, kind, used, start = self.made, self.env.scene, mujoco.mjtState.mjSTATE_INTEGRATION, self.used, self.start
        now = np.zeros(mujoco.mj_stateSize(s.m, kind))
        mujoco.mj_getState(s.m, s.d, now, kind)
        if self.build(room, words):
            return True
        env = self.house(old[0], old[1])
        env.reset(old[2], room=old[0], words=old[1], tries=8)          # the same seed gives the same scene
        self.take(env, old[0])
        self.start, self.used, self.made = start, used, old
        mujoco.mj_setState(env.scene.m, env.scene.d, now, kind)
        mujoco.mj_forward(env.scene.m, env.scene.d)
        self.draw()
        self.look()
        return False

    def take(self, env, room):
        """Remember how the scene begins, for the button "Start over"."""
        import mujoco
        import numpy as np
        self.env, self.room, s = env, room, env.scene
        kind = mujoco.mjtState.mjSTATE_INTEGRATION
        self.start = np.zeros(mujoco.mj_stateSize(s.m, kind))
        mujoco.mj_getState(s.m, s.d, self.start, kind)
        self.used = False
        s.m.vis.global_.offheight, s.m.vis.global_.offwidth = SIZE
        self.renderer = mujoco.Renderer(s.m, *SIZE)
        self.middle = np.array([*s.spot.cells.mean(0), s.spot.height + 0.08])
        self.found = self.click = self.named = None
        self.turn[:] = [0.0, 0.0, 1.0]
        self.board.set(room=room, table=[p.word for p in s.placed], task=None, phases=[], result=None)
        self.draw()
        self.look()

    def restart(self):
        import mujoco

        from ita_sim.robot import HandController
        env, s = self.env, self.env.scene
        mujoco.mj_setState(s.m, s.d, self.start, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(s.m, s.d)
        env.ctrl, env.steps, env.held, env.hits, self.found = HandController(env.arm, env.kin), 0, 0, [], None
        env.path, self.used = [], False

    def tidy(self):
        """Between two instructions: put down what the hand still holds and bring the arm back to its start. The table stays
        as it is. These movements are always the same and written by hand; the model has no part in them."""
        import mujoco
        import numpy as np

        from ita_sim.robot import CONTROL_DT, HOME, HandController
        env, s = self.env, self.env.scene
        steps, next_at = round(CONTROL_DT / s.m.opt.timestep), time.time()

        def move(dz=0.0, grip=None, q=None):
            nonlocal next_at
            if q is None:
                env.ctrl.act([0, 0, dz, 0, 0, 0, env.ctrl.grip * 2 - 1 if grip is None else grip])
            else:
                env.arm.command(q, 0.0)
            mujoco.mj_step(s.m, s.d, steps)
            self.draw()
            next_at = max(next_at + 0.066 / self.speed, time.time() - 0.1)
            time.sleep(max(0.0, next_at - time.time()))

        def rests():
            """Does the thing in the hand touch something that is not the robot?"""
            pairs = [(g, h) if s.is_robot[h] else (h, g) for g, h, _ in s.contacts() if s.is_robot[g] != s.is_robot[h]]
            held = {int(s.root[s.m.geom_bodyid[g]]) for g, _ in pairs}
            return not held or any(not s.is_robot[g] and not s.is_robot[h] and (s.root[s.m.geom_bodyid[g]] in held or s.root[s.m.geom_bodyid[h]] in held)
                                   for g, h, _ in s.contacts())

        if env.ctrl.grip > 0.5:
            for _ in range(60):
                if rests():
                    break
                move(-0.35)
        for _ in range(5):
            move(0.0, -1)
        for _ in range(12):
            move(0.4, -1)
        q = env.arm.state().q.copy()
        for k in range(1, 26):
            move(q=q + (HOME - q) * (1 - np.cos(np.pi * k / 25)) / 2)
        for _ in range(8):
            move(q=HOME)
        env.ctrl, env.steps, env.held, env.hits, env.path, self.found = HandController(env.arm, env.kin), 0, 0, [], [], None

    # ------------------------------------------------------------------ jobs
    def do_draw(self):
        self.draw()

    def do_room(self, room):
        if room not in {r["id"] for r in self.board.state["rooms"]}:
            raise ValueError("there is no such room")
        self.board.set(wait="Moving to the room")
        if not self.build_or_stay(room):
            self.board.say("I found no free place for objects in that room just now, so I stay here. Please try again.", "error")

    def do_scene(self):
        self.board.set(wait="Making a new scene")
        if not self.build_or_stay(self.room):
            self.board.say("I found no other scene in this room just now. Press New scene to try again.", "error")

    def do_again(self):
        self.restart()
        self.board.set(task=None, phases=[], result=None)
        self.draw()
        self.look()

    def do_instruction(self, text, exact=False):
        from ita_policy.understand import CannotDo, understand
        text = " ".join(str(text).split())[:200]
        self.board.say(text, "you")
        try:
            m = understand(text)
        except CannotDo as e:
            self.board.say(str(e), "refused")
            return
        sentence = text.lower() if exact else m.sentence
        if not exact and sentence != text.lower().strip(" .!"):
            self.board.say(f"I understood: {sentence}", "info")
        if m.note:
            self.board.say(m.note, "info")
        if self.used:
            self.tidy()
        why = self.why_not(m.words)
        if why.startswith("It is already"):
            self.board.set(task=None, phases=[], result=None)
            self.board.say(why, "info")
            return
        if why:
            self.board.set(wait="Making a scene with " + " and ".join(f"the {w}" for w in m.words[:2] if w))
            if not self.build_or_stay(self.room, m.words):
                self.board.say(f"I can't do this here: {why}. I also could not build a new scene for it in this room. "
                               "Try again, or another room.", "error")
                return
            self.board.set(wait="")
            self.board.say(f"New scene, because {why}.", "info")
            if self.room not in self.trained and self.env.object_split == "train":
                self.board.say("There is no new model of one of these objects, so all objects here are ones it knows.", "info")
        self.drive(m.words, sentence, m.trained)

    # ------------------------------------------------------------------ one task
    def why_not(self, words) -> str:
        """Why this task can't be done with what is on the table, or ""."""
        import numpy as np

        from ita_sim.tasks import NEXT_TO, Task
        s = self.env.scene
        here = {p.word: p for p in s.placed}
        for w in filter(None, words[:2]):
            if w not in here:
                return f"there is no {w} for me on this table"
            if s.centre(here[w])[2] < s.spot.height - 0.02:
                return f"the {w} is not on the table any more"
        a, b, relation = here[words[0]], here[words[1]] if words[1] else None, words[2]
        for p in s.placed:
            p.xy = s.centre(p)[:2].copy()                              # it may have been moved since the scene was made
        if b:
            gap = np.linalg.norm(a.xy - b.xy) - a.radius - b.radius
            test = Task("place", a, b, relation, "", s.z_range(a)[0])
            if gap < NEXT_TO if relation == "next to" else test.done(s):
                return f"It is already {relation} the {b.word}."
        for p, n in zip((a, b), self.env._count_pixels([p for p in (a, b) if p])):
            if n < 40:
                return f"my camera does not see the {p.word}"
        if not a.item.graspable:
            return f"this {a.word} is too flat for my fingers"
        if s.spot.margin[np.argmin(np.linalg.norm(s.spot.cells - a.xy, axis=1))] < 0.3 * a.radius:
            return f"the {a.word} is too close to the edge"        # the tests ask for more room; here it may try
        if relation == "next to":
            others = [p for p in s.placed if p is not a and p is not b]
            if gap < NEXT_TO + 0.02 or not len(self.env.free_next_to([a, b, *others], s.spot)):
                return f"there is no free place next to the {b.word}"
        return ""

    def fits(self, words) -> bool:
        return not self.why_not(words)

    def loose_things(self) -> dict:
        """Things of the room itself that can be moved: body -> name."""
        import mujoco

        from ita_sim import assets
        s, info = self.env.scene, assets.room_objects(self.room)
        ours, found = {p.body for p in s.placed}, {}
        for j in range(s.m.njnt):
            body = int(s.root[s.m.jnt_bodyid[j]])
            thing = info.get(s.name(mujoco.mjtObj.mjOBJ_BODY, body)) if s.m.jnt_type[j] == 0 and body not in ours else None
            if thing:
                found[body] = self.room_word(thing)
        return found

    @staticmethod
    def room_word(thing):
        from ita_sim import assets
        return assets.ROOM_WORDS.get(thing["category"]) or \
            re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", thing["category"]).lower()

    def drive(self, words, sentence, trained):
        """Let the robot try. True or False, or None when it was stopped.
        A model that learned it says itself when it is finished. For older models the simulator ends the task."""
        import numpy as np

        from ita_sim.tasks import NEXT_TO
        env, s, self.used = self.env, self.env.scene, True
        env.give_task(words, command=sentence)
        a, b = env.task.target, env.task.dest
        z0, loose = [s.centre(p)[2] for p in s.placed], self.loose_things()
        low, taken = {q: s.d.xpos[q][2] for q in loose}, ""             # something of the room that it lifted by mistake
        closed_at, up, done, info, next_at = None, [], False, {}, time.time()
        phases = dict.fromkeys(["Right object", "Lifted"] + (["Right place"] if b else []) + ["Finished"], "")
        new_room = self.room not in self.trained

        def there():
            gap = np.linalg.norm(s.centre(a)[:2] - s.centre(b)[:2])
            return gap < (a.radius + b.radius + NEXT_TO if words[2] == "next to" else 0.75 * b.size[:2].min() / 2)

        self.board.set(task=dict(sentence=sentence, trained=trained, new_room=new_room), result=None, phases=list(phases.items()))
        said, sure = False, 0                                          # the model said "finished"; looks in a row at which it did
        while not done and not self.stop.is_set():
            actions = self.think()
            env.cfg.hold_steps = 5 if self.over is None else 30         # it gets 2 seconds to see that it is done
            sure = sure + 1 if (self.over or 0) > 0.5 else 0
            if sure >= 2:                                               # one look is too early: things still move
                said = True
                break
            for action in actions:
                if action[6] > 0 and closed_at is None:
                    closed_at = self.nearest()
                _, done, info = env.step(action)
                up += [p for i, p in enumerate(s.placed) if p not in up and s.centre(p)[2] > z0[i] + 0.04]
                if not taken and not up and action[6] > 0:
                    taken = next((name for q, name in loose.items() if s.d.xpos[q][2] > low[q] + 0.04), "")
                before = dict(phases)
                if closed_at or up:
                    phases["Right object"] = "yes" if not taken and (up[0] if up else closed_at) is a else "no"
                if a in up:
                    phases["Lifted"] = "yes"
                    if b:
                        phases["Right place"] = "yes" if there() else ""
                if phases != before:
                    self.board.set(phases=list(phases.items()))
                if self.speed <= 1 or env.steps % round(self.speed) == 0 or done:
                    self.draw()
                next_at = max(next_at + 0.066 / self.speed, time.time() - 0.1)
                if next_at > time.time():
                    time.sleep(max(0.0, next_at - time.time()))
                if done or self.stop.is_set():
                    break
        self.look()
        env.cfg.hold_steps = 5
        if not done and not said:
            self.board.set(result="stopped")
            self.board.say("Stopped.", "info")
            return None
        ok = env.held > 0 if said else bool(info["success"])
        if ok:
            text = f"Done in {env.steps * 0.066:.0f} seconds."
        else:
            wrong = [p.word for p in up if p is not a]
            text = ("I thought I was finished, but no: " if said else "Not done: ") + (
                f"I lifted the {wrong[0]}, not the {a.word}." if wrong and a not in up else
                f"I lifted a {taken} that belongs to the room, not the {a.word} I was asked for." if taken and a not in up else
                "I never closed my hand." if closed_at is None else
                f"I closed my hand at the {closed_at.word}, not at the {a.word}." if a not in up and closed_at is not a else
                f"I reached the {a.word}, but could not lift it." if a not in up else
                f"I lifted the {a.word}, but not high enough, or I lost it." if not b else
                f"I lifted the {a.word}, but did not bring it to the {b.word}." if not there() else
                f"I brought the {a.word} to the {b.word}, but did not leave it there correctly.")
        self.board.set(phases=[(k, "yes" if ok else v or "no") for k, v in phases.items()], result="yes" if ok else "no")
        self.board.say(text, "yes" if ok else "no")
        cell = self.score["AB"[new_room] + "AB"[not trained]]
        cell[0], cell[1] = cell[0] + ok, cell[1] + 1
        self.board.set(score=self.score)
        return ok

    def answer(self):
        while not self.brain.poll(1):
            if self.brain_process.poll() is not None:
                raise RuntimeError("the model has stopped, please close and start the dashboard again")
        return self.brain.recv()

    def think(self):
        """Show the model what the robot sees now, get the next movements."""
        from ita_sim.scene import WRIST_CAM
        env = self.env
        env.cfg.images = True
        obs = env.observe()
        env.cfg.images = False
        self.brain.send((obs, dict(scene=env.camera_info(), wrist=env.camera_info(WRIST_CAM))))
        self.look(obs)
        actions, self.found, self.over = self.answer()
        return actions

    def nearest(self):
        import numpy as np
        s = self.env.scene
        hand = (s.spot.base + s.R_base @ self.env.arm.state().pos)[:2]
        return min(s.placed, key=lambda p: max(0, np.linalg.norm(s.centre(p)[:2] - hand) - p.radius)
                   + 1e-3 * np.linalg.norm(s.centre(p)[:2] - hand))

    # ------------------------------------------------------------------ pictures
    def close_view(self):
        if self.renderer:
            self.renderer.close()
        self.renderer = None

    def look(self, obs=None):
        """The two small pictures: exactly what the model gets."""
        from ita_sim.scene import SCENE_CAM, WRIST_CAM
        self.board.show("robot", obs["scene"] if obs else self.env.render(SCENE_CAM))
        self.board.show("wrist", obs["wrist"] if obs else self.env.render(WRIST_CAM))

    def camera(self):
        import mujoco
        import numpy as np

        from ita_sim.scene import SCENE_CAM
        if self.view == "robot":
            return SCENE_CAM
        s, cam, (turn, tilt, zoom) = self.env.scene, mujoco.MjvCamera(), self.turn
        way = self.middle - s.d.cam_xpos[s.m.camera(SCENE_CAM).id]
        far = np.linalg.norm(way)
        side, down = np.degrees(np.arctan2(way[1], way[0])), np.degrees(np.arcsin(way[2] / far))
        top = self.view == "top"
        cam.lookat[:] = self.middle
        cam.azimuth = (np.degrees(s.spot.yaw) if top else side) + turn
        cam.elevation = float(np.clip((-85 if top else down) + tilt, -89, 5))
        want = zoom * (1.3 if top else 1.35 * far)
        az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
        back = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        cam.distance = max(0.25, min(want, self.free_way(back, want + 0.1) - 0.1))
        return cam

    def free_way(self, direction, most):
        """How far the camera can go back before a wall or a cupboard. The arm and our objects do not count."""
        import mujoco
        import numpy as np
        s, gone, gid = self.env.scene, 0.0, np.zeros(1, np.int32)
        ours = {p.body for p in s.placed}
        for _ in range(40):
            r = mujoco.mj_ray(s.m, s.d, self.middle + gone * direction, direction, None, 1, -1, gid)
            if r < 0 or gone + r > most:
                return most
            gone += r
            if not s.is_robot[gid[0]] and s.root[s.m.geom_bodyid[gid[0]]] not in ours:
                return gone
            gone += 0.005
        return most

    def stand(self):
        """Draws a frame of aluminium profiles where the simulation has a plain pillar.

        Only in the big picture: the two small ones must stay as they were when the model was trained.
        """
        import mujoco
        import numpy as np

        from ita_sim.robot import PREFIX
        s, view = self.env.scene, self.renderer.scene
        pillar = s.m.geom(PREFIX + "pedestal").id
        for g in view.geoms[:view.ngeom]:
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == pillar:
                g.rgba[3] = 0
        high, box, rod = s.spot.base[2] - s.spot.ground, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
        metal, dark, black, green = (0.70, 0.72, 0.74), (0.17, 0.18, 0.20), (0.05, 0.05, 0.05), (0.2, 0.9, 0.4)
        parts = [(box, (0.125, 0.105, 0.008), (0, 0, high - 0.008), metal),                       # plate under the arm
                 (box, (0.088, 0.073, max(high / 2 - 0.045, 0.005)), (0, 0, high / 2), dark)]     # the closed body
        for a in (-1, 1):
            for b in (-1, 1):
                parts += [(box, (0.015, 0.015, max(high / 2 - 0.023, 0.005)), (a * 0.095, b * 0.08, high / 2 + 0.007), metal),
                          (rod, (0.006, 0.006, 0.013), (a * 0.095, b * 0.08, 0.018), black),      # feet
                          (rod, (0.022, 0.022, 0.005), (a * 0.095, b * 0.08, 0.005), black),
                          (rod, (0.007, 0.007, 0.004), (a * 0.108, b * 0.088, high + 0.002), black)]     # screws
            for z in (0.045, high - 0.031):
                parts += [(box, (0.080, 0.013, 0.015), (0, a * 0.08, z), metal), (box, (0.013, 0.065, 0.015), (a * 0.095, 0, z), metal)]
            if high > 0.35:                                                                       # air slits on both sides
                parts += [(box, (0.045, 0.001, 0.003), (0, a * 0.074, 0.12 + 0.016 * k), black) for k in range(6)]
        parts.append((rod, (0.005, 0.005, 0.002), (0.05, 0.0745, high - 0.075), green))
        for kind, size, at, colour in parts:
            if view.ngeom >= view.maxgeom:
                break
            turn = s.R_base if colour != green else s.R_base @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])
            where = np.array([*s.spot.base[:2], s.spot.ground]) + s.R_base @ np.array([at[0] - 0.035, at[1], at[2]])
            g = view.geoms[view.ngeom]
            mujoco.mjv_initGeom(g, kind, np.array(size, float), where, turn.ravel(), np.array([*colour, 1], np.float32))
            g.category = mujoco.mjtCatBit.mjCAT_STATIC
            g.specular, g.shininess, g.reflectance = (0.6, 0.5, 0.0) if colour == metal else (0.2, 0.2, 0.0)
            view.ngeom += 1

    def draw(self):
        self.renderer.update_scene(self.env.scene.d, self.camera())
        if self.click:
            (x, y), self.click = self.click, None
            self.named = self.thing_at(x, y)
        self.stand()
        image = self.renderer.render()
        if self.aim and self.found is not None:
            image = self.mark(image.copy())
        if self.named:
            image = self.write_name(image.copy())
        self.board.show("main", image)

    def thing_at(self, x, y):
        """What the person clicked on: (name, body, point in the frame of that body), or None. Only for the person."""
        import mujoco
        import numpy as np

        from ita_sim import assets
        if not (0 <= x < 1 and 0 <= y < 1):
            return None
        s, (h, w), show = self.env.scene, SIZE, mujoco.MjvOption()
        ours = {p.body: p for p in s.placed}

        def hit(dx, dy):
            at, geom, flex, skin = np.zeros((3, 1)), np.full((1, 1), -1, np.int32), np.full((1, 1), -1, np.int32), np.full((1, 1), -1, np.int32)
            body = mujoco.mjv_select(s.m, s.d, show, w / h, x + dx / w, 1 - y - dy / h, self.renderer.scene, at, geom, flex, skin)
            return (int(s.root[body]) if body > 0 else 0), at.ravel()

        body, at = hit(0, 0)
        if body not in ours:                                           # a near miss of a small object counts too
            for k in range(8):
                near = hit(10 * np.cos(k * np.pi / 4), 10 * np.sin(k * np.pi / 4))
                if near[0] in ours:
                    body, at = near
                    break
        turn = s.d.xmat[body].reshape(3, 3)
        if body in ours:
            p = ours[body]
            top = np.array([*s.centre(p)[:2], s.z_range(p)[1]])
            return p.word + ("" if p.item.graspable else " (only a place, I can't lift it)"), body, turn.T @ (top - s.d.xpos[body])
        thing = assets.room_objects(self.room).get(s.name(mujoco.mjtObj.mjOBJ_BODY, body))
        if not thing or not re.fullmatch("[A-Z][A-Za-z]+", thing["category"]):       # the robot, a wall, the floor
            return None
        word, name = assets.ROOM_WORDS.get(thing["category"]), self.room_word(thing)
        return name + (" (part of the room)" if word or thing["is_static"] else " (not learned yet)"), body, turn.T @ (at - s.d.xpos[body])

    def write_name(self, image):
        """The name of the clicked thing above it. It is drawn after the picture is made, the robot never sees it."""
        import cv2
        (name, body, point), s, (h, w) = self.named, self.env.scene, SIZE
        place = self.on_picture(s.d.xpos[body] + s.d.xmat[body].reshape(3, 3) @ point)
        if place is None:
            return image
        x, y, _ = place
        (wide, high), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        left, low = min(max(x - wide // 2 - 10, 4), w - wide - 24), max(y - 22, high + 20)
        cv2.line(image, (x, y), (x, low), (20, 23, 26), 5, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, low), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(image, (left, low - high - 16), (left + wide + 20, low), (255, 255, 255), -1)
        cv2.putText(image, name, (left + 10, low - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 23, 26), 2, cv2.LINE_AA)
        return image

    def on_picture(self, where):
        """Where a point of the room is in the big picture: x, y and pixels per metre there. None when it is not in it."""
        import numpy as np
        (h, w), two = SIZE, self.renderer.scene.camera
        pos, ahead, up = (np.mean([getattr(c, k) for c in two], 0) for k in ("pos", "forward", "up"))
        right, f = np.cross(ahead, up), h / 2 * two[0].frustum_near / two[0].frustum_top
        v = where - pos
        depth = v @ ahead
        if depth < 0.05:
            return None
        x, y = int(w / 2 + f * (v @ right) / depth), int(h / 2 - f * (v @ up) / depth)
        return (x, y, f / depth) if 0 <= x < w and 0 <= y < h else None

    def mark(self, image):
        """Rings where the model believes the object and the place are. Only for the person, the robot never sees them."""
        import cv2
        import numpy as np
        s, w = self.env.scene, SIZE[1]
        for point, thing, colour in zip(self.found, (self.env.task.target, self.env.task.dest), ((255, 176, 32), (64, 196, 255))):
            if thing is None:
                continue
            place = self.on_picture(s.spot.base + s.R_base @ np.asarray(point, float))
            if place is None:
                continue
            x, y, metre = place
            size = int(np.clip(0.04 * metre, 10, 60))
            cv2.circle(image, (x, y), size, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.circle(image, (x, y), size, colour, 3, cv2.LINE_AA)
            (wide, high), _ = cv2.getTextSize(thing.word, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            left = x + size + 8 if x + size + wide + 24 < w else x - size - wide - 22
            cv2.rectangle(image, (left, y - high // 2 - 7), (left + wide + 14, y + high // 2 + 7), (20, 23, 26), -1)
            cv2.putText(image, thing.word, (left + 7, y + high // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
        return image


# =========================================================================== the page
class Handler(BaseHTTPRequestHandler):
    protocol_version, disable_nagle_algorithm = "HTTP/1.1", True
    board: Board
    robot: Robot

    def log_message(self, *_):
        pass

    def answer(self, body=b"", kind="application/json", code=200, **headers):
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", **headers}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        self.wfile.write(body)

    def ours(self):
        """Only our own page on this computer may talk to the robot, not some other web page in the browser."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        try:
            if not self.ours():
                self.answer(code=403)
            elif path == "/":
                self.answer((ROOT / "scripts/v2_app.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/hello":
                self.answer(b'{"app": "ita-v2"}')
            elif path == "/instructions_v2.csv":
                self.answer((ROOT / "docs/instructions_v2.csv").read_bytes(), "text/csv; charset=utf-8",
                            Content_Disposition="attachment; filename=instructions_v2.csv")
            elif path in ("/picture/main", "/picture/robot", "/picture/wrist"):
                new = self.board.picture(path[9:], int(query) if query.isdigit() else 0)
                self.answer(new[1], "image/jpeg", Picture=new[0]) if new else self.answer(code=204)
            elif path == "/events":
                self.events()
            else:
                self.answer(code=404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        q = self.board.join()
        try:
            while True:
                try:
                    text = "data: " + q.get(timeout=3)
                except queue.Empty:
                    text = ": still here"
                self.wfile.write((text + "\n\n").encode())
                self.wfile.flush()
        finally:
            self.board.leave(q)

    def do_POST(self):
        body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 10_000))
        # a page of another site cannot send this header without asking first
        if self.path != "/do" or not self.ours() or self.headers.get("X-Robot") != "1":
            return self.answer(code=403)
        try:
            job = json.loads(body)
            self.answer(code=200 if self.robot.ask(job["cmd"], job.get("args", [])) else 409)
        except (ValueError, KeyError, IndexError, TypeError):
            self.answer(code=400)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="outputs/v2_full2/best.pt")
    p.add_argument("--brain-python", default="", help="Python with PyTorch, if this one has none that fits")
    p.add_argument("--room", type=int, default=1, help="iTHOR number of the first room")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--stay", action="store_true", help="keep running when no page is open")
    p.add_argument("--brain", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.brain:
        return brain(a.brain, a.model)
    os.chdir(ROOT)
    Handler.board = board = Board()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.daemon_threads = True
    Handler.robot = robot = Robot(a, board)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=robot.work, daemon=True).start()
    print(f"open http://localhost:{a.port}", flush=True)
    began = time.time()
    try:
        while a.stay or board.pages or time.time() - (board.last_seen or began + 150) < 30:
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    os._exit(0)                                                        # the model process ends when its pipe closes


if __name__ == "__main__":
    main()
