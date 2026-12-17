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
        elif cmd == "guide":                               # Step 36: arg = (name, "pick" | "place", held, its z0)
            name, mode, held, z0 = arg
            sim.guide_held, sim.guide_held_z0 = held, z0
            conn.send(sim.guide(name, mode, frames))
        elif cmd == "scan":                                # Step 36: camera positions of all objects
            conn.send(sim.scan())
        elif cmd == "held":                                # Step 36: is the object still in the hand? (camera)
            conn.send(sim.held_check())
        elif cmd == "release":                             # Step 36: release help (open the gripper)
            conn.send(sim.release(frames))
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


# Step 36 ablation: which parts of the position guidance are on. Default = the final guidance (v8).
#   place        carry the held object to just above the place when the place skill starts
#   held         camera "is it really in the hand?" before carrying; else back to the pick skill (re-grasp)
#   release      open the gripper when it is right above the place and the policy hesitates / wants to carry it away
#   rebind_obj   before a pick chunk: heading for ANOTHER object -> move above the instructed one
#   rebind_place before a place chunk: carrying it away (> 6 cm) -> bring it back above the place
#   slip         camera check after every carrying chunk: slipped out -> re-grasp
#   turn         re-grasp of a box: turn the hand across its short side (camera shape)
#   lift         gripped but not lifted at the carry check -> lift it 5 cm first (tried in v9, not in the final)
GUIDE_PARTS_DEFAULT = "place,held,release,rebind_obj,rebind_place,slip,turn"


def guide_parts() -> set[str]:
    return set(os.environ.get("ITA_GUIDE_PARTS", GUIDE_PARTS_DEFAULT).split(","))


def run_episodes(policy, episodes: list[Episode], n_workers: int = 8, flip: bool = True,
                 max_steps: int | None = None, log=print, progress: str | Path | None = None,
                 tag: str = "") -> list[Episode]:
    """Run every episode in the simulator with `policy`; returns them with success / steps filled in.

    progress: a .jsonl file. Every finished episode is appended to it at once (flushed to disk), and episodes
    already in it (same `tag`, e.g. the checkpoint path + its modification time) are not run again. So a run
    killed by a crash, a restart or a sleeping laptop continues where it stopped when it is started again."""
    queue = list(episodes)
    done_eps: list[Episode] = []
    P = guide_parts()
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
            if ep.extra.get("guide"):                     # Step 36: one camera look: where is every object?
                workers[w].send("scan", None)
                g = ep.extra["guide"]
                g["refs"] = workers[w].recv()["objects"]
                g["pos_pick"] = (g["refs"].get(g["obj"]) or [None])[:3] if g["refs"].get(g["obj"]) else None

    def guide_now(w: int, mode: str) -> bool:
        """Step 36: camera-located position guidance (fix WHERE); returns True if the task is already done."""
        st, ep = active[w], active[w]["ep"]
        g = ep.extra["guide"]
        name = g["obj"] if mode == "pick" else g["place"]
        ref = (g.get("refs") or {}).get(g["obj"])
        z0 = ref[3] if ref is not None and len(ref) > 3 else None      # its BOTTOM height before the grasp
        workers[w].send("guide", (name, mode, g["obj"], z0))
        r = workers[w].recv()
        st["hist"] = r["hist"]
        ep.steps += r["steps"]
        ep.extra["states"].append(r["state"])
        g.setdefault("log", []).append([mode, ep.steps, r["pos"] is not None, r.get("reached"),
                                        "not_held" if r.get("not_held") else ""])
        g["last"] = ep.steps
        if r.get("not_held"):                     # the grasp failed: back to the pick skill, above the object again
            g["retries"] = g.get("retries", 0) + 1
            for k in ("phase", "grasp_z", "grasp_step", "last_z"):
                ep.extra.pop(k, None)
            g["n_place"] = 0
            if g["retries"] <= 3:
                return guide_now(w, "pick")
            return bool(r["done"])
        g[f"n_{mode}"] = g.get(f"n_{mode}", 0) + 1
        g[f"pos_{mode}"] = r["pos"]
        if mode == "place" and g.get("n_place", 0) == 1:          # first carry of this grasp: (re)start the timer
            g["place_goal"], g["hover_since"] = r.get("goal"), None
        return bool(r["done"])

    def wrong_object(w: int, a: np.ndarray) -> bool:
        """Step 36, BEFORE a chunk is executed (pick skill, gripper open): does the chunk end at ANOTHER object than
        the instructed one (semantic rebinding as in ReGuide)? Endpoint = hand + sum of the chunk's position deltas."""
        ep = active[w]["ep"]
        g = ep.extra["guide"]
        if "rebind_obj" not in P:
            return False
        if ep.extra.get("phase", 0) != 0 or g.get("n_pick", 0) >= 4 or not g.get("pos_pick"):
            return False
        a = np.asarray(a)
        if (a[:, 6] > 0).any():                                   # closing: it is already grasping something
            return False
        hand = np.asarray(ep.extra["states"][-1][:3])
        end = hand[:2] + a[:, :2].sum(0) * 0.05                   # OSC: action 1 = 5 cm per step
        d_right = np.linalg.norm(end - np.asarray(g["pos_pick"][:2]))
        d_wrong = min([np.linalg.norm(end - np.asarray(p[:2])) for n, p in g["refs"].items() if n != g["obj"]]
                      or [np.inf])
        return d_wrong < 0.06 and d_right > 0.08

    def wrong_place(w: int, a: np.ndarray) -> bool:
        """Step 36, BEFORE a chunk (place skill, after the first carry, still holding): would the chunk take the held
        object more than 6 cm away from the instructed place (e.g. back to its habitual place)? Then it is not
        executed and the object is brought back above the place (post-hand-back assistance, max 4 times)."""
        ep = active[w]["ep"]
        g = ep.extra["guide"]
        if ep.extra.get("phase", 0) < 1 or not g.get("pos_place") or not (1 <= g.get("n_place", 0) < 5):
            return False
        a = np.asarray(a)
        if a[0, 6] <= 0:                                          # not holding any more (already released)
            return False
        hand = np.asarray(ep.extra["states"][-1][:3])
        # where the hand is when it opens (or at the end): releasing next to the place is blocked as well
        k = int(np.argmax(a[:, 6] <= 0)) if (a[:, 6] <= 0).any() else len(a)
        end = hand[:2] + a[:k, :2].sum(0) * 0.05
        return np.linalg.norm(end - np.asarray(g["pos_place"][:2])) > 0.06

    def maybe_guide(w: int, a: np.ndarray) -> bool:
        """AFTER a chunk: when the place skill starts, carry the held object to just above the instructed place;
        re-guide (max 2 extra times) when the hand drifts > 5 cm away from it while still holding."""
        ep = active[w]["ep"]
        g = ep.extra["guide"]
        phase, hand = ep.extra.get("phase", 0), np.asarray(ep.extra["states"][-1][:3])
        closed = bool(np.asarray(a)[-1, 6] > 0)
        if phase >= 1 and g.get("place") and g.get("n_place", 0) == 0 and "place" in P:
            return guide_now(w, "place")
        if phase >= 1 and closed and g.get("n_place", 0) >= 1:   # carrying: did it slip out? (camera, every chunk)
            h = {"held": True}
            if "slip" in P:
                workers[w].send("held", None)
                h = workers[w].recv()
            if not h["held"]:
                g.setdefault("log", []).append(["slipped", ep.steps])
                g["retries"] = g.get("retries", 0) + 1
                for k in ("phase", "grasp_z", "grasp_step", "last_z"):
                    ep.extra.pop(k, None)
                g["n_place"] = 0                                  # carry again after the new grasp
                if g["retries"] <= 3:
                    return guide_now(w, "pick")
                return False
            # release help: held right above the place (2-3 cm) for >= 24 steps without opening -> open the gripper
            pg = g.get("place_goal") if "release" in P else None
            if pg is not None and np.linalg.norm(hand[:2] - np.asarray(pg[:2])) < 0.03 and hand[2] < pg[2] + 0.03:
                if g.get("hover_since") is None:
                    g["hover_since"] = ep.steps
                elif ep.steps - g["hover_since"] >= 24:
                    workers[w].send("release", None)
                    r = workers[w].recv()
                    st = active[w]
                    st["hist"] = r["hist"]
                    ep.steps += r["steps"]
                    ep.extra["states"].append(r["state"])
                    g.setdefault("log", []).append(["release", ep.steps])
                    g["hover_since"] = None
                    g["released"] = g.get("released", 0) + 1
                    return bool(r["done"])
            else:
                g["hover_since"] = None
        return False

    try:
        start(list(range(len(workers))))
        while active:
            ids = sorted(active)
            instr = [current_instruction(active[w]["ep"]) for w in ids]
            if isinstance(policy, ReplayPolicy):
                actions = policy.act_slots(ids, instr)
            else:
                actions = policy.act([active[w]["hist"] for w in ids], instr)
            rebind = {w for w, a in zip(ids, actions) if active[w]["ep"].extra.get("guide") and wrong_object(w, a)}
            def near_goal(w):
                g = active[w]["ep"].extra["guide"]
                pg, hand = g.get("place_goal"), np.asarray(active[w]["ep"].extra["states"][-1][:3])
                return pg is not None and np.linalg.norm(hand[:2] - np.asarray(pg[:2])) < 0.03 and hand[2] < pg[2] + 0.03
            replace = {w for w, a in zip(ids, actions) if w not in rebind and active[w]["ep"].extra.get("guide")
                       and wrong_place(w, a) and (("release" in P and near_goal(w)) or "rebind_place" in P)}
            rebind |= replace
            for w, a in zip(ids, actions):
                if w not in rebind:
                    workers[w].send("step", a)
            finished = []
            for w, a in zip(ids, actions):
                st = active[w]
                ep = st["ep"]
                if w in rebind:                          # Step 36: heading for another object / place -> back
                    g = ep.extra["guide"]
                    pg, hand = g.get("place_goal"), np.asarray(ep.extra["states"][-1][:3])
                    if w in replace and "release" in P and near_goal(w):
                        # right above the place and the model wants to carry it away: release it HERE
                        workers[w].send("release", None)
                        rr = workers[w].recv()
                        st["hist"] = rr["hist"]
                        ep.steps += rr["steps"]
                        ep.extra["states"].append(rr["state"])
                        g.setdefault("log", []).append(["release", ep.steps])
                        g["released"] = g.get("released", 0) + 1
                        done = bool(rr["done"])
                    else:
                        done = guide_now(w, "place" if w in replace else "pick")
                    limit = max_steps or MAX_STEPS.get(ep.suite, 300)
                    if not done and ep.steps < limit:
                        continue
                    r = {"done": done, "hist": st["hist"], "steps": 0, "state": ep.extra["states"][-1]}
                else:
                    r = workers[w].recv()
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
                if ep.extra.get("guide") and not r["done"] and r["hist"] is not None:
                    if maybe_guide(w, np.asarray(a)[: r["steps"]] if r["steps"] else np.asarray(a)):
                        r["done"] = True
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
                                                "obj_lift": ep.extra.get("obj_lift"),
                                                "guide": (ep.extra.get("guide") or {}).get("log")}) + "\n")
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
