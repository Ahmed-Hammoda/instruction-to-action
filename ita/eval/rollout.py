"""Closed-loop evaluation in the LIBERO simulator (Step 11).

The loop for one episode (one task, one of its 50 fixed initial states):

    1. env.reset(); env.set_init_state(init_states[i]); 10 no-op steps so the objects settle.
    2. Repeat until success or `max_steps` control steps:
         camera images -> rotate 180° (the simulator renders upside down vs the dataset)
                       -> resize to 224 -> frozen DINOv2 (exactly the clean "view 0" of the cache)
         robot state   -> [eef pos (3) | axis-angle of eef quat (3) | gripper qpos (2)], normalised
         instruction   -> CLIP embedding (the cached one for the 40 training instructions)
         last 2 frames of all of that -> policy -> chunk of 16 actions -> unnormalise
         execute the first `execute_steps` (8) of them, then look again ("receding horizon")
    3. Success = the simulator reports done=True (the goal predicate of the task holds).

Speed: the physics and rendering run on the CPU, one simulator per worker PROCESS (`SimWorker`).
All workers move in lockstep: the main process collects their observations, runs the image encoder and
the policy ONCE on the whole batch on the GPU, and sends each worker its 8 actions. When an episode
ends, that worker immediately starts the next one from the queue.

Policies (anything with `act(batch_obs) -> (B, k, 7) raw actions`):
    LearnedPolicy  a trained checkpoint (diffusion or regression)
    ReplayPolicy   the "if-else" baseline: look up the instruction, replay one recorded human demo
                   open loop (it never looks at the scene)
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

NOOP = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
SETTLE_STEPS = 10
# Step limits per suite, as in the LIBERO / OpenVLA evaluations (longest demo of the suite + margin).
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


# --------------------------------------------------------------------------- observation conventions

def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion -> axis-angle (3,), exactly robosuite's quat2axisangle (dataset convention)."""
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-10:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def obs_to_state(obs: dict) -> np.ndarray:
    """The 8-D robot state exactly as in the dataset."""
    return np.concatenate([obs["robot0_eef_pos"], quat_to_axis_angle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]]).astype(np.float32)


def obs_to_frame(obs: dict, flip: bool = True) -> dict:
    """Simulator observation -> what the policy needs from one frame (images upright like the dataset)."""
    f = (lambda im: np.ascontiguousarray(im[::-1, ::-1])) if flip else np.ascontiguousarray
    return {"scene": f(obs["agentview_image"]), "wrist": f(obs["robot0_eye_in_hand_image"]),
            "state": obs_to_state(obs)}


# --------------------------------------------------------------------------- simulator worker process

def _worker_main(conn, flip: bool) -> None:
    ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)        # no multi-GB core dump if MuJoCo/EGL crashes
    os.environ.setdefault("MUJOCO_GL", "egl")
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

    def cameras(on: bool):
        """Rendering the 2 cameras is most of a step's cost in WSL (~35 ms per image, measured). The policy
        only looks at the last 2 frames of each chunk, so during the other steps the cameras are off."""
        for name in cams:
            env.env._observables[name].set_enabled(on)

    def observe() -> dict:
        """A fresh observation WITH images, rendered now (does not rely on robosuite's camera sampling
        timer, which can skip the first frame after re-enabling). Matches an always-on run (checked)."""
        cameras(True)
        return env.env._get_observations(force_update=True)

    env, key, init_states, obs, frames, cams = None, None, None, None, None, []
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":                                 # arg = (suite, task_id, init_index, record)
            suite_name, task_id, init_idx, record = arg
            if key != (suite_name, task_id):
                if env is not None:
                    env.close()
                suite = benchmark.get_benchmark_dict()[suite_name]()
                task = suite.get_task(task_id)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                # hard_reset=False: reset() rewinds the same MuJoCo model. The default rebuilds it every
                # episode and leaks ~50-100 MB each time (measured), which filled the RAM.
                with contextlib.redirect_stdout(io.StringIO()):
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256,
                                             hard_reset=False)
                env.seed(0)
                init_states, key = suite.get_task_init_states(task_id), (suite_name, task_id)
                cams = [n for n in env.env._observables if n.endswith("_image")]
            cameras(True)
            env.reset()
            obs = env.set_init_state(init_states[init_idx])
            for _ in range(SETTLE_STEPS):
                obs, _, _, _ = env.step(NOOP.tolist())
            frames = [] if record else None
            fr = obs_to_frame(obs, flip)
            if frames is not None:
                frames.append(np.concatenate([fr["scene"], fr["wrist"]], axis=1))
            conn.send({"hist": [fr, fr]})                  # history padded by repeating the first frame
        elif cmd == "step":                                # arg = (k, 7) raw actions
            k = len(arg)
            done, n, prev_obs = False, 0, obs
            for i, a in enumerate(arg):
                cameras(frames is not None)                # videos need every frame
                prev_obs = obs
                obs, _, done, _ = env.step(np.asarray(a, dtype=np.float64).tolist())
                n += 1
                if frames is None and not done and i >= k - 2:
                    obs = observe()                        # the 2 frames the policy will look at
                if frames is not None:
                    fr = obs_to_frame(obs, flip)
                    frames.append(np.concatenate([fr["scene"], fr["wrist"]], axis=1))
                if done:
                    break
            if done and "agentview_image" not in obs:       # finished mid-chunk, no images needed any more
                conn.send({"hist": None, "done": True, "steps": n,
                           "state": obs_to_state(obs)})
            else:
                conn.send({"hist": [obs_to_frame(prev_obs, flip), obs_to_frame(obs, flip)],
                           "done": bool(done), "steps": n})
        elif cmd == "save_video":                          # arg = path or None
            if arg and frames:
                import imageio.v2 as imageio
                Path(arg).parent.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(arg, frames, fps=20)
            frames = None
            conn.send(True)
        elif cmd == "close":
            if env is not None:
                env.close()
            conn.send(True)
            os._exit(0)                                     # skip the EGL teardown (can segfault)


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class SimWorker:
    def __init__(self, flip: bool = True):
        ctx = mp.get_context("spawn")                      # never fork a process that has CUDA open
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, flip), daemon=True)
        # One math thread per simulator: with many workers, numpy/torch thread pools only fight each other.
        old = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})
        try:
            self.proc.start()                              # the child inherits these variables
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def send(self, cmd: str, arg=None):
        self.conn.send((cmd, arg))

    def recv(self):
        return self.conn.recv()

    def close(self):
        try:
            self.send("close"); self.recv()
        except (EOFError, BrokenPipeError, OSError):
            pass
        self.proc.join(timeout=5)


# --------------------------------------------------------------------------- policies

class LearnedPolicy:
    """A trained checkpoint + the frozen encoders, applied to a batch of simulator observation histories."""

    def __init__(self, ckpt_path: str | Path, cache_dir: str | Path, device: str = "cuda", seed: int = 0,
                 execute_steps: int = 8, inference_steps: int | None = None, noise_scale: float = 1.0):
        from ita.data.embed import DinoEncoder
        from ita.training import load_policy

        self.device = torch.device(device)
        self.policy, self.state_norm, self.action_norm, ckpt = load_policy(
            ckpt_path, self.device, inference_steps=inference_steps, noise_scale=noise_scale)
        self.cfg = ckpt["cfg"]
        self.name = self.policy.name
        self.dino = DinoEncoder(self.cfg["encoders"]["vision"], self.device)
        self.image_size = self.cfg["encoders"]["image_size"]
        self.execute_steps = execute_steps
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        cache = Path(os.path.expanduser(str(cache_dir)))
        lang = np.load(cache / "lang.npz", allow_pickle=True)
        self._lang = {str(t).strip().lower(): torch.from_numpy(e).float() for t, e in zip(lang["text"], lang["emb"])}
        self._clip = None
        self.times_ms: list[tuple[int, float]] = []         # (batch size, ms) per call

    def lang_embedding(self, instruction: str) -> torch.Tensor:
        """The cached CLIP embedding for a training instruction; any other sentence is encoded live."""
        key = instruction.strip().lower()
        if key not in self._lang:
            if self._clip is None:
                from ita.data.embed import ClipTextEncoder
                self._clip = ClipTextEncoder(self.cfg["encoders"]["text"], "cpu")
            self._lang[key] = self._clip([instruction])[0]
        return self._lang[key]

    @torch.no_grad()
    def encode_images(self, imgs: np.ndarray) -> torch.Tensor:
        """(N, 256, 256, 3) uint8 upright -> (N, 384), the same path as the cache's clean view 0."""
        from ita.data.embed import make_views
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(self.device)
        return self.dino(make_views(x, 1, self.image_size)[:, 0]).to(self.device)

    @torch.no_grad()
    def act(self, hists: list[list[dict]], instructions: list[str]) -> np.ndarray:
        """hists: per env, the last T_o frames (oldest first). Returns (B, execute_steps, 7) raw actions."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        B, T = len(hists), len(hists[0])
        frames = [f for h in hists for f in h]                                      # B*T, env-major
        feats = self.encode_images(np.stack([f["scene"] for f in frames] + [f["wrist"] for f in frames]))
        scene, wrist = feats[:B * T].view(B, T, -1), feats[B * T:].view(B, T, -1)
        state = torch.from_numpy(np.stack([f["state"] for f in frames])).view(B, T, -1).to(self.device)
        obs = {"img_scene": scene, "img_wrist": wrist, "state": self.state_norm.normalize(state),
               "lang": torch.stack([self.lang_embedding(s) for s in instructions]).to(self.device)}
        chunk = self.policy.predict(self.policy.model, obs, generator=self.generator)   # (B, H, 7) in [-1, 1]
        a = self.action_norm.unnormalize(chunk[:, : self.execute_steps]).clamp(-1, 1)
        a[..., 6] = torch.where(a[..., 6] >= 0, 1.0, -1.0)  # gripper: the demos only use -1 (open) / +1 (close)
        out = a.cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.times_ms.append((B, (time.perf_counter() - t0) * 1000))
        return out

    def start_episode(self, slot: int, instruction: str) -> None:
        pass


class ReplayPolicy:
    """The "if-else" baseline: `if instruction == X: play back recorded demo X`. Blind to the scene."""

    name = "replay"

    def __init__(self, demos: dict[str, np.ndarray], execute_steps: int = 8):
        self.demos = {k.strip().lower(): v for k, v in demos.items()}             # instruction -> (T, 7)
        self.execute_steps = execute_steps
        self.t: dict[int, int] = {}
        self.slot_of: list[int] = []
        self.times_ms: list[tuple[int, float]] = []

    def start_episode(self, slot: int, instruction: str) -> None:
        self.t[slot] = 0

    def act_slots(self, slots: list[int], instructions: list[str]) -> np.ndarray:
        out = []
        for s, ins in zip(slots, instructions):
            demo, t = self.demos[ins.strip().lower()], self.t[s]
            chunk = demo[t:t + self.execute_steps]
            if len(chunk) < self.execute_steps:                                     # demo over: stand still
                chunk = np.concatenate([chunk, np.repeat(NOOP[None], self.execute_steps - len(chunk), 0)])
            self.t[s] = t + self.execute_steps
            out.append(chunk)
        return np.stack(out)


# --------------------------------------------------------------------------- the evaluation loop

@dataclass
class Episode:
    suite: str
    task_id: int
    init_index: int
    instruction: str
    video: str | None = None                  # save a video of this episode (path prefix, no extension)
    success: bool = False
    steps: int = 0
    extra: dict = field(default_factory=dict)


def run_episodes(policy, episodes: list[Episode], n_workers: int = 8, flip: bool = True,
                 max_steps: int | None = None, log=print) -> list[Episode]:
    """Run every episode in the simulator with `policy`; returns them with success / steps filled in."""
    queue = list(episodes)
    workers = [SimWorker(flip) for _ in range(min(n_workers, len(queue)))]
    active: dict[int, dict] = {}                     # worker index -> {"ep", "hist"}
    done_eps: list[Episode] = []
    t0 = time.time()

    def start(ids: list[int]):
        """Hand the next queued episodes to the free workers `ids` (reset all first, then collect)."""
        started = []
        for w in ids:
            if queue:
                ep = queue.pop(0)
                workers[w].send("reset", (ep.suite, ep.task_id, ep.init_index, ep.video is not None))
                started.append((w, ep))
        for w, ep in started:
            active[w] = {"ep": ep, "hist": workers[w].recv()["hist"]}
            ep.extra["states"] = [active[w]["hist"][-1]["state"]]                # arm state at the start
            policy.start_episode(w, ep.instruction)

    try:
        start(list(range(len(workers))))
        while active:
            ids = sorted(active)
            instr = [active[w]["ep"].instruction for w in ids]
            if isinstance(policy, ReplayPolicy):
                actions = policy.act_slots(ids, instr)
            else:
                actions = policy.act([active[w]["hist"] for w in ids], instr)
            for w, a in zip(ids, actions):
                workers[w].send("step", a)
            finished = []
            for w in ids:
                r, st = workers[w].recv(), active[w]
                ep = st["ep"]
                st["hist"] = r["hist"]
                ep.steps += r["steps"]
                ep.extra.setdefault("states", []).append(r["state"] if r["hist"] is None
                                                         else r["hist"][-1]["state"])   # arm state after each chunk
                limit = max_steps or MAX_STEPS.get(ep.suite, 300)
                if r["done"] or ep.steps >= limit:
                    ep.success = r["done"]
                    workers[w].send("save_video", f"{ep.video}_{'success' if ep.success else 'fail'}.mp4"
                                    if ep.video else None)
                    workers[w].recv()
                    done_eps.append(ep)
                    finished.append(w)
                    del active[w]
                    n = len(done_eps)
                    if n % 10 == 0 or n == len(episodes):
                        sr = np.mean([e.success for e in done_eps])
                        log(f"  [{n:4d}/{len(episodes)}] success so far {sr:.1%} | {(time.time() - t0) / 60:.1f} min")
            start(finished)
    finally:
        for wk in workers:
            wk.close()
    return sorted(done_eps, key=lambda e: (e.task_id, e.init_index))


def summarize(episodes: list[Episode]) -> dict:
    by_task: dict[int, list[Episode]] = {}
    for e in episodes:
        by_task.setdefault(e.task_id, []).append(e)
    per_task = {t: {"instruction": es[0].instruction, "success_rate": float(np.mean([e.success for e in es])),
                    "n": len(es), "successes": int(sum(e.success for e in es)),
                    "mean_steps_success": float(np.mean([e.steps for e in es if e.success]))
                    if any(e.success for e in es) else None}
                for t, es in sorted(by_task.items())}
    return {"success_rate": float(np.mean([e.success for e in episodes])),
            "n_episodes": len(episodes), "per_task": per_task,
            "episodes": [{"task_id": e.task_id, "init": e.init_index, "success": e.success, "steps": e.steps}
                         for e in episodes]}


def save_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
