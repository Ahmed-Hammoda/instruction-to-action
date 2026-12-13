"""The robot side of the demo app (simulator + Phase 5 model + auto-correct). Started by scripts/app_live.py; it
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
            try:
                c = json.loads(line)
            except ValueError:
                continue
            if c["cmd"] == "stop":
                self.stop_flag.set()
            elif c["cmd"] == "camera":
                self.cam = c["name"]
                if not self.busy_now:
                    self.jobs.put(("refresh",))
            else:
                self.jobs.put((c["cmd"], *c.get("args", [])))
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
        self.say("Ready. Type a command below, or click one of the examples on the left. Typos and your own "
                 "wording are fine: I'll tell you what I understood.")
        self.event("ready")
        self.busy(False)

    def scene_changed(self) -> None:
        self.event("scene", text=f"{SUITE_NAMES[self.suite]} · task {self.task} · start position {self.init % 50}")
        here = [self.names[self.suite][t] for t in range(len(self.names[self.suite]))
                if t == self.task or self.same_scene(self.suite, t)]
        self.event("examples", items=here[:5])

    # ------------------------------------------------------------------ jobs
    def do_refresh(self) -> None:
        self.picture_now()

    def do_command(self, text: str, keep: bool) -> None:
        r = self.matcher.match(text, self.allowed)
        if not r["known"]:
            self.say(f"Sorry, I can't do that: it isn't one of the tasks I know.\n"
                     f"(closest: \"{r['instruction']}\", similarity {r['score']:.2f}, I need 0.80)", "refuse")
            return
        instr = r["instruction"]
        fixed = r["corrected"] != " ".join(text.strip().lower().split())
        self.say(f'I understood: "{instr}"', "robot")
        self.say(f"confidence {r['score']:.2f}" + (f' · after spelling fix: "{r["corrected"]}"' if fixed else ""),
                 "info")

        suite, task = self.pick_place(self.where[instr.strip().lower()])
        if (suite, task) != (self.suite, self.task):
            if suite == self.suite and self.same_scene(suite, task):
                self.sim.set_goal(suite, task)                    # same kitchen: only the success test changes
                self.suite, self.task = suite, task
            else:
                self.say(f"This task is in another scene ({SUITE_NAMES[suite]}); building it ...", "info")
                self.sim.load(suite, task)
                self.suite, self.task, keep = suite, task, False
                self.scene_changed()
        self.instruction = instr
        self.event("task", text=instr)
        limit = self.max_steps.get(suite, 300)
        if keep and self.since_reset + limit <= HORIZON:
            self.hist = self.sim.observe_now()
        else:
            if keep:
                self.say("The simulator needs a reset now (1000-step limit): starting from a fresh position.", "info")
            self.hist, self.since_reset = self.sim.reset(self.init), 0
        self.picture_now()
        self.event("scene", text=f"{SUITE_NAMES[self.suite]} · task {self.task} · start position {self.init % 50}")
        self.execute(limit)

    def pick_place(self, places: list[tuple[str, int]]) -> tuple[str, int]:
        """Prefer a task that runs in the scene already on screen (no rebuild); else the first suite listed."""
        for s, t in places:
            if (s, t) == (self.suite, self.task) or (s == self.suite and self.same_scene(s, t)):
                return s, t
        return places[0]

    def same_scene(self, suite: str, task: int) -> bool:
        """Same suite, every goal object present, and the same simulator state layout (same kitchen)."""
        try:
            states = self.bench[suite].get_task_init_states(task)
            return self.sim.can_set_goal(suite, task) and \
                len(states[0]) == len(self.sim.env.env.sim.get_state().flatten())
        except Exception:                                            # noqa: BLE001
            return False

    def execute(self, limit: int) -> None:
        steps, t0 = 0, time.time()
        dt = 1.0 / (CONTROL_HZ * self.args.speed)
        tick = {"t": time.time()}

        def on_step():
            wait = dt - (time.time() - tick["t"])
            if wait > 0:
                time.sleep(wait)
            tick["t"] = time.time()

        while steps < limit and not self.stop_flag.is_set():
            actions = self.policy.act([self.hist], [self.instruction])[0]
            r = self.sim.step(actions, display=self.picture, display_every=self.args.frame_every, on_step=on_step)
            steps += r["steps"]
            if r["done"]:
                self.since_reset += steps
                self.say(f"Done ✔  in {steps / CONTROL_HZ:.1f} s", "ok")
                return
            self.hist = r["hist"]
        self.since_reset += steps
        if self.stop_flag.is_set():
            self.say("Stopped.", "info")
        else:
            self.say(f"Failed ✘  (time limit {limit / CONTROL_HZ:.0f} s). Try again, or press New start.", "fail")

    def do_reset(self, next_start: bool) -> None:
        if next_start:
            self.init += 1
        self.hist, self.since_reset = self.sim.reset(self.init), 0
        self.picture_now()
        self.event("scene", text=f"{SUITE_NAMES[self.suite]} · task {self.task} · start position {self.init % 50}")
        self.say(f"Scene reset (start position {self.init % 50}).", "info")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(PROJECT_ROOT / "outputs" / "regression_lang_all90" / "best.pt"))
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
