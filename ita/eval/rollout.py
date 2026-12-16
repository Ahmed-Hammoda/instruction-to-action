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
    """One simulator process. It runs ita/eval/sim.py's LiberoSim, the same code as the live demo."""
    ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)        # no multi-GB core dump if MuJoCo/EGL crashes
    from ita.eval.sim import LiberoSim

    sim, frames = LiberoSim(flip), None
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":  # arg = (suite, task_id, init_index, record, goal_task, watch_tasks[, goal_state])
            suite_name, task_id, init_idx, record, goal_task, watch_tasks, *custom = arg
            sim.load(suite_name, task_id)                  # scene + start positions of task_id
            goal = task_id if goal_task is None else goal_task
            if sim.goal_key != (suite_name, goal):         # success test of another task (instruction swap)
                sim.set_goal(suite_name, goal, use_its_starts=False)
            if custom and custom[0]:                       # a goal that no LIBERO task has (composition test)
                sim.set_custom_goal(custom[0])
            sim.watch(suite_name, watch_tasks or [])
            hist = sim.reset(init_idx)
            g0 = custom[0][0] if custom and custom[0] else None   # composition test: follow the object to move
            sim.track(g0[1] if g0 and g0[0].lower() in ("on", "in") else None)
            frames = [np.concatenate([hist[-1]["scene"], hist[-1]["wrist"]], axis=1)] if record else None
            conn.send({"hist": hist})                      # history padded by repeating the first frame
        elif cmd == "step":                                # arg = (k, 7) raw actions
            conn.send(sim.step(arg, frames))
        elif cmd == "save_video":                          # arg = path or None
            if arg and frames:
                import imageio.v2 as imageio
                Path(arg).parent.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(arg, frames, fps=20)
            frames = None
            conn.send(True)
        elif cmd == "close":
            sim.close()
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
        self.word_tokens = bool(self.cfg["model"].get("lang_tokens", False))   # Phase 5 model: word-level input
        self._words: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._clip_words = None
        self.times_ms: list[tuple[int, float]] = []         # (batch size, ms) per call
        self.guide_w = float(os.environ.get("ITA_GUIDE_W", "0"))       # Step 35e: 0 = off (default, unchanged)
        self.guide_ref = os.environ.get("ITA_GUIDE_REF", "mean")

    def lang_embedding(self, instruction: str) -> torch.Tensor:
        """The cached CLIP embedding for a training instruction; any other sentence is encoded live."""
        key = instruction.strip().lower()
        if key not in self._lang:
            if self._clip is None:
                from ita.data.embed import ClipTextEncoder
                self._clip = ClipTextEncoder(self.cfg["encoders"]["text"], "cpu")
            self._lang[key] = self._clip([instruction])[0]
        return self._lang[key]

    def lang_words(self, instruction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Phase 5 models: (sentence vector (512), word-piece states (L, 512), mask (L,)) of ANY sentence, encoded
        exactly as the training bank (ita/data/language.py: clip_encode), cached per sentence."""
        key = instruction.strip().lower()
        if key not in self._words:
            from ita.data.language import clip_encode, load_clip
            if self._clip_words is None:
                self._clip_words = load_clip(self.cfg["encoders"]["text"], "cpu")
            pooled, tokens, mask = clip_encode(*self._clip_words, [key], self.cfg["model"]["lang_max_len"], "cpu")
            self._words[key] = (pooled[0], tokens[0].float(), mask[0])
        return self._words[key]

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
        hists = [h[-self.cfg["data"]["obs_history"]:] for h in hists]  # the simulator gives 2 frames; keep T_o
        B, T = len(hists), len(hists[0])
        frames = [f for h in hists for f in h]                                      # B*T, env-major
        feats = self.encode_images(np.stack([f["scene"] for f in frames] + [f["wrist"] for f in frames]))
        scene, wrist = feats[:B * T].view(B, T, -1), feats[B * T:].view(B, T, -1)
        state = torch.from_numpy(np.stack([f["state"] for f in frames])).view(B, T, -1).to(self.device)
        obs = {"img_scene": scene, "img_wrist": wrist, "state": self.state_norm.normalize(state),
               "lang": torch.stack([self.lang_embedding(s) for s in instructions]).to(self.device)}
        if self.word_tokens:
            w = [self.lang_words(s) for s in instructions]
            obs["lang"] = torch.stack([x[0] for x in w]).to(self.device)
            obs["lang_tokens"] = torch.stack([x[1] for x in w]).to(self.device)
            obs["lang_mask"] = torch.stack([x[2] for x in w]).to(self.device)
        chunk = self.policy.predict(self.policy.model, obs, generator=self.generator)   # (B, H, 7) in [-1, 1]
        if self.guide_w:
            chunk = self._guide(chunk, obs, instructions)
        a = self.action_norm.unnormalize(chunk[:, : self.execute_steps]).clamp(-1, 1)
        a[..., 6] = torch.where(a[..., 6] >= 0, 1.0, -1.0)  # gripper: the demos only use -1 (open) / +1 (close)
        out = a.cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.times_ms.append((B, (time.perf_counter() - t0) * 1000))
        return out

    # ---------------------------------------------------------------- Step 35e: language guidance (test time only)
    PLACES = ["on the plate", "in the black bowl", "in the white bowl", "on the stove", "on top of the cabinet",
              "in the basket", "in the tray", "on the wine rack", "on top of the shelf", "to the left of the plate",
              "to the right of the plate", "in the front compartment of the caddy", "in the back compartment of the caddy",
              "in the left compartment of the caddy", "in the right compartment of the caddy"]

    def _guide(self, chunk: torch.Tensor, obs: dict, instructions: list[str]) -> torch.Tensor:
        """Classifier-free-guidance-like push for the place skill ("place it <place>") only:
            chunk = c + w * (c - c_ref)
        c_ref = the prediction for the neutral "place it" (ITA_GUIDE_REF=null) or the mean prediction over all OTHER
        places (ITA_GUIDE_REF=mean): the action moves further in the direction the place words point to.
        Full sentences (the old tasks) and "pick up ..." are never changed."""
        rows = [i for i, s in enumerate(instructions) if s.strip().lower().startswith("place it ")]
        if not rows:
            return chunk
        out = chunk.clone()
        for i in rows:
            place = instructions[i].strip().lower()[len("place it "):]
            refs = ["place it"] if self.guide_ref == "null" else [f"place it {p}" for p in self.PLACES if p != place]
            o = {k: v[i:i + 1].expand(len(refs), *v.shape[1:]) for k, v in obs.items()
                 if k in ("img_scene", "img_wrist", "state")}
            w = [self.lang_words(s) for s in refs]
            o["lang"] = torch.stack([x[0] for x in w]).to(self.device)
            o["lang_tokens"] = torch.stack([x[1] for x in w]).to(self.device)
            o["lang_mask"] = torch.stack([x[2] for x in w]).to(self.device)
            ref = self.policy.predict(self.policy.model, o, generator=self.generator).mean(0)
            out[i] = chunk[i] + self.guide_w * (chunk[i] - ref)
        return out.clamp(-1, 1)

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
    goal_task: int | None = None              # success = THIS task's goal (default: task_id). Scene and start
                                              # positions always come from task_id (instruction-swap test)
    switch: tuple[int, str] | None = None     # (after n steps, new instruction): change the command mid-episode
    watch: list[int] | None = None            # also record which of these tasks' goals were reached
    success: bool = False
    steps: int = 0
    extra: dict = field(default_factory=dict)


def current_instruction(ep: Episode) -> str:
    plan = ep.extra.get("plan")
    if plan:                                                       # Step 31: run the command as skills
        return plan[ep.extra.get("phase", 0)]
    return ep.switch[1] if ep.switch is not None and ep.steps >= ep.switch[0] else ep.instruction


def advance_plan(ep: Episode, actions: np.ndarray, state: np.ndarray) -> None:
    """Step 31, after each executed chunk of an episode with ep.extra["plan"] = ["pick up X", "place it Y", ...]:
        pick  -> place  once the gripper is closed and the hand is LIFT_M (3 cm) above where it closed, or 24 steps
                        after it closed (the rule that cut the training demos: lift, at most 25 frames)
        place -> next pick (two-object commands) once the gripper opens again.
    actions: the (k, 7) raw actions just executed; state: the 8-D robot state after them."""
    from ita.data.skills import LIFT_M
    x = ep.extra
    phase, z = x.get("phase", 0), float(state[2])
    closed = actions[:, 6] > 0
    if phase % 2 == 0:                                             # picking
        if closed[-1]:
            if x.get("grasp_z") is None:                           # closed during this chunk: lowest known z
                x["grasp_z"], x["grasp_step"] = min(float(x.get("last_z", z)), z), ep.steps
            if z >= x["grasp_z"] + LIFT_M or ep.steps - x["grasp_step"] >= 24:
                phase += 1
        else:
            x["grasp_z"] = None                                    # opened again (missed): keep picking
    elif not closed[-1] and phase + 1 < len(x["plan"]):            # released: next object
        phase, x["grasp_z"] = phase + 1, None
    if phase != x.get("phase", 0):
        x.setdefault("switches", []).append(ep.steps)              # step at which each next skill started
    x["phase"], x["last_z"] = phase, z


def _episode_key(ep: Episode) -> str:
    key = [ep.suite, ep.task_id, ep.init_index, ep.instruction, ep.goal_task,
           ep.switch, ep.extra.get("test"), ep.extra.get("sentence")]
    return json.dumps(key + [ep.extra["plan"]] if ep.extra.get("plan") else key)


def _load_progress(path: Path, tag: str) -> dict[str, dict]:
    """Finished episodes of an interrupted run with the same `tag` (else start over: the old file is set aside)."""
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    try:
        head = json.loads(lines[0]) if lines else {}
    except json.JSONDecodeError:
        head = {}
    if head.get("tag") != tag:
        path.rename(path.with_suffix(f".old{int(time.time())}.jsonl"))
        return {}
    out = {}
    for line in lines[1:]:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                 # a line cut off by the crash
            continue
        out[r["key"]] = r
    return out


def run_episodes(policy, episodes: list[Episode], n_workers: int = 8, flip: bool = True,
                 max_steps: int | None = None, log=print, progress: str | Path | None = None,
                 tag: str = "") -> list[Episode]:
    """Run every episode in the simulator with `policy`; returns them with success / steps filled in.

    progress: a .jsonl file. Every finished episode is appended to it at once (flushed to disk), and episodes
    already in it (same `tag`, e.g. the checkpoint path + its modification time) are not run again. So a run
    killed by a crash, a restart or a sleeping laptop continues where it stopped when it is started again."""
    queue = list(episodes)
    done_eps: list[Episode] = []
    pfile = None
    if progress is not None:
        progress = Path(progress)
        progress.parent.mkdir(parents=True, exist_ok=True)
        old = _load_progress(progress, tag)
        if old:
            keep = []
            for ep in queue:
                r = old.get(_episode_key(ep))
                if r is None:
                    keep.append(ep)
                    continue
                ep.success, ep.steps = r["success"], r["steps"]
                if r.get("watch_hit") is not None:
                    ep.extra["watch_hit"] = r["watch_hit"]
                if r.get("switches") is not None:
                    ep.extra["switches"] = r["switches"]
                done_eps.append(ep)
            queue = keep
            log(f"  [resume] {len(done_eps)} of {len(episodes)} episodes already done (from {progress.name}), "
                f"{len(queue)} to run")
        new_file = not progress.exists()
        pfile = progress.open("a")
        if new_file:
            pfile.write(json.dumps({"tag": tag}) + "\n")
            pfile.flush()
    if not queue:
        if pfile:
            pfile.close()
        return sorted(done_eps, key=lambda e: (e.task_id, e.init_index))
    workers = [SimWorker(flip) for _ in range(min(n_workers, len(queue)))]
    active: dict[int, dict] = {}                     # worker index -> {"ep", "hist"}
    t0 = time.time()

    def start(ids: list[int]):
        """Hand the next queued episodes to the free workers `ids` (reset all first, then collect)."""
        started = []
        for w in ids:
            if queue:
                ep = queue.pop(0)
                workers[w].send("reset", (ep.suite, ep.task_id, ep.init_index, ep.video is not None,
                                          ep.goal_task, ep.watch, ep.extra.get("goal_state")))
                started.append((w, ep))
        for w, ep in started:
            active[w] = {"ep": ep, "hist": workers[w].recv()["hist"]}
            ep.extra["states"] = [active[w]["hist"][-1]["state"]]                # arm state at the start
            policy.start_episode(w, ep.instruction)

    try:
        start(list(range(len(workers))))
        while active:
            ids = sorted(active)
            instr = [current_instruction(active[w]["ep"]) for w in ids]
            if isinstance(policy, ReplayPolicy):
                actions = policy.act_slots(ids, instr)
            else:
                actions = policy.act([active[w]["hist"] for w in ids], instr)
            for w, a in zip(ids, actions):
                workers[w].send("step", a)
            finished = []
            for w, a in zip(ids, actions):
                r, st = workers[w].recv(), active[w]
                ep = st["ep"]
                st["hist"] = r["hist"]
                ep.steps += r["steps"]
                if ep.watch is not None:
                    ep.extra["watch_hit"] = r.get("watch_hit", [])
                if r.get("obj_lift") is not None:
                    ep.extra["obj_lift"] = float(r["obj_lift"])
                ep.extra.setdefault("states", []).append(r["state"] if r["hist"] is None
                                                         else r["hist"][-1]["state"])   # arm state after each chunk
                if ep.extra.get("plan"):
                    advance_plan(ep, np.asarray(a)[: r["steps"]] if r["steps"] else np.asarray(a),
                                 ep.extra["states"][-1])
                limit = max_steps or MAX_STEPS.get(ep.suite, 300)
                if r["done"] or ep.steps >= limit:
                    ep.success = r["done"]
                    workers[w].send("save_video", f"{ep.video}_{'success' if ep.success else 'fail'}.mp4"
                                    if ep.video else None)
                    workers[w].recv()
                    done_eps.append(ep)
                    if pfile is not None:                # saved at once: survives a crash or a restart
                        pfile.write(json.dumps({"key": _episode_key(ep), "success": bool(ep.success),
                                                "steps": int(ep.steps),
                                                "watch_hit": ep.extra.get("watch_hit"),
                                                "switches": ep.extra.get("switches"),
                                                "obj_lift": ep.extra.get("obj_lift")}) + "\n")
                        pfile.flush()
                        os.fsync(pfile.fileno())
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
        if pfile is not None:
            pfile.close()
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
