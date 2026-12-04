"""Type an instruction and watch the trained policy do it live in the MuJoCo window (Step 12).

    python scripts/run_live.py --instruction "put the bowl on the plate"
    python scripts/run_live.py --policy regression            # the regression baseline instead
    python scripts/run_live.py --ckpt outputs/xyz/best.pt      # any checkpoint from scripts/07_train_policy.py

The instruction does not have to match a training sentence exactly. It is matched to the closest task of the
suite by meaning (CLIP text similarity) to pick the scene and the success test, but the POLICY receives the
sentence you typed, so rewordings ("place the bowl onto the plate") test the model's language understanding.

After each attempt the terminal prints SUCCESS or FAIL and waits for the next command:
    <instruction>     same start position, new instruction (same kitchen: the window stays open)
    + <instruction>   continue from where the robot is now, without resetting the scene
    n                 next start position (objects placed slightly differently), same instruction
    r                 repeat the last attempt
    q                 quit (closing the window also quits)

Viewer: left-drag rotate, right-drag move, scroll zoom, [ and ] switch to the robot's cameras.
Needs a display: on Windows 11, WSLg provides one. --headless runs without a window (testing).
"""

import argparse
import ctypes
import os
import sys
import time

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)     # no multi-GB core dump if MuJoCo/EGL/GLFW crashes
os.environ.setdefault("MUJOCO_GL", "egl")          # offscreen camera images; the window itself uses GLFW

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ita.data.embed import sim_task_names  # noqa: E402
from ita.eval.rollout import MAX_STEPS, LearnedPolicy  # noqa: E402
from ita.eval.sim import LiberoSim  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

CONTROL_HZ = 20
HORIZON = 1000              # robosuite stops accepting actions after this many steps since the last reset


def match_task(policy: LearnedPolicy, instruction: str, names: list[str]) -> tuple[int, float]:
    """Closest task of the suite by CLIP text similarity (1.0 = the exact training sentence)."""
    q = policy.lang_embedding(instruction)
    sims = torch.stack([policy.lang_embedding(n) for n in names]) @ q
    i = int(sims.argmax())
    return i, float(sims[i])


def free_camera_from(cam, model, data, name, distance=1.0):
    """Start the mouse-controlled camera at the fixed camera `name` (as in scripts/02b_sim_live.py)."""
    import mujoco
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    forward = -data.cam_xmat[cid].reshape(3, 3)[:, 2]
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = data.cam_xpos[cid] + distance * forward
    cam.distance = distance
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    cam.elevation = np.degrees(np.arcsin(forward[2]))


class Window:
    """The live MuJoCo window (or nothing with --headless)."""

    def __init__(self, sim: LiberoSim, headless: bool, speed: float):
        self.viewer, self.speed, self.t = None, speed, time.time()
        if not headless:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(sim.mj_model, sim.mj_data)
            with self.viewer.lock():
                free_camera_from(self.viewer.cam, sim.mj_model, sim.mj_data, "agentview")

    def running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def tick(self) -> None:
        """After every control step: redraw, and wait so the robot moves in real time (x speed)."""
        if self.viewer is None:
            return
        self.viewer.sync()
        wait = 1 / (CONTROL_HZ * self.speed) - (time.time() - self.t)
        if wait > 0:
            time.sleep(wait)
        self.t = time.time()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()


def attempt(sim, win, policy, instruction, hist, max_steps) -> tuple[bool, int]:
    """Run the policy until the task's success test passes or `max_steps` control steps."""
    steps = 0
    while steps < max_steps and win.running():
        actions = policy.act([hist], [instruction])[0]
        r = sim.step(actions, on_step=win.tick)
        steps += r["steps"]
        if r["done"]:
            return True, steps
        hist = r["hist"]
    return False, steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instruction", default=None, help="first instruction (asked for if omitted)")
    p.add_argument("--policy", default="diffusion", help="uses outputs/<policy>_<suite>/best.pt")
    p.add_argument("--ckpt", default=None, help="a checkpoint path (overrides --policy)")
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--init-state", type=int, default=0, help="which of the 50 fixed start positions")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast")
    p.add_argument("--max-steps", type=int, default=None, help="default: the suite's evaluation limit")
    p.add_argument("--headless", action="store_true", help="no window (for testing)")
    args = p.parse_args()

    cfg = load_config()
    ckpt = args.ckpt or str(PROJECT_ROOT / "outputs" / f"{args.policy}_{args.suite}" / "best.pt")
    print(f"[load] {ckpt}", flush=True)
    policy = LearnedPolicy(ckpt, cfg["data"]["cache_dir"], execute_steps=cfg["eval"]["execute_steps"])
    names = sim_task_names(args.suite)
    max_steps = args.max_steps or MAX_STEPS.get(args.suite, 300)
    print(f"[load] {policy.name} policy | {args.suite}: {len(names)} tasks, e.g. " +
          "; ".join(f'"{n}"' for n in names[:3]), flush=True)

    instruction = args.instruction or input("Instruction> ").strip()
    task, sim_score = match_task(policy, instruction, names)
    sim = LiberoSim(flip=cfg["eval"]["flip_sim_images"])
    sim.load(args.suite, task)
    init = args.init_state
    hist = sim.reset(init)
    win = Window(sim, args.headless, args.speed)
    since_reset = 0

    try:
        while win.running():
            print(f'\n[run] "{instruction}"  ->  task {task}: "{names[task]}" (match {sim_score:.2f}) '
                  f"| start position {init % 50}", flush=True)
            ok, steps = attempt(sim, win, policy, instruction, hist, min(max_steps, HORIZON - since_reset))
            since_reset += steps
            print(f"[{'SUCCESS' if ok else 'FAIL'}] after {steps} steps ({steps / CONTROL_HZ:.1f} s of robot time)",
                  flush=True)

            cmd = input("next> (instruction | + instruction | n | r | q) ").strip()
            if cmd in ("q", "quit", "exit"):
                break
            keep_state = cmd.startswith("+")
            if cmd == "n":
                init += 1
            elif cmd not in ("", "r"):
                instruction = cmd.lstrip("+").strip()
                new_task, sim_score = match_task(policy, instruction, names)
                if new_task != task:
                    if sim.can_set_goal(args.suite, new_task):
                        sim.set_goal(args.suite, new_task)          # same scene: only the success test changes
                    else:
                        print("[info] that task uses another scene: restart with --instruction", flush=True)
                        continue
                    task = new_task
            if keep_state and since_reset + max_steps <= HORIZON:
                hist = sim.observe_now()                             # continue from the current state
            else:
                if keep_state:
                    print("[info] the simulator needs a reset now (1000-step limit); starting fresh", flush=True)
                hist, since_reset = sim.reset(init), 0
    except (KeyboardInterrupt, EOFError):
        pass
    print("bye", flush=True)
    sys.stdout.flush()
    os._exit(0)                                       # skip the EGL/GLFW teardown, which can segfault


if __name__ == "__main__":
    main()
