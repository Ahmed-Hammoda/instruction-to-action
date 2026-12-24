"""Demos -> training examples.

`pack` puts all demos of a folder into two files, because reading single pictures out of thousands of videos is slow:
    pictures.bin   every picture as JPEG, one behind the other
    steps.npz      where each picture starts, and the numbers of every step
"""
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ita_policy.model import look_back

CAMS = ("scene", "wrist")
NUMBERS = ("hand_pos", "hand_rot", "grip", "action", "target_pos", "dest_pos", "wrist_cam_pos", "wrist_cam_rot")


def _read_demo(path):
    from ita_sim.record import load_demo
    d = load_demo(path)
    jpg = []
    for t in range(d["meta"]["steps"]):
        for c in CAMS:
            b = io.BytesIO()
            Image.fromarray(d[c][t]).save(b, "JPEG", quality=92)
            jpg.append(b.getvalue())
    rows = {k: d[k] for k in NUMBERS}
    rows["learn"] = d["learn"] > 0 if "learn" in d else np.ones(len(d["action"]), bool)
    rows["pushed"] = np.abs(d["action"] - d["executed"]).max(1) > 1e-6
    cam = {k: d[k].astype(np.float32) for k in ("scene_cam_K", "scene_cam_pos", "scene_cam_rot", "wrist_cam_K")}
    return jpg, rows, cam, d["meta"]


def pack(demos, out, workers: int = 4):
    """demos: folders of clean demos."""
    import multiprocessing as mp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    size, rows, cams, metas, at = [], [], [], [], 0
    with open(out / "pictures.tmp", "wb") as f, mp.get_context("spawn").Pool(workers) as pool:
        for i, (jpg, r, cam, meta) in enumerate(pool.imap(_read_demo, demos, chunksize=4)):
            f.write(b"".join(jpg))
            size += [len(j) for j in jpg]
            rows.append(r), cams.append(cam), metas.append(meta)
            if (i + 1) % 500 == 0:
                print(f"packed {i + 1}/{len(demos)}", flush=True)
    steps = np.array([m["steps"] for m in metas])
    np.savez(out / "steps.npz", start=np.r_[0, np.cumsum(size)].astype(np.int64), first=np.r_[0, np.cumsum(steps)],
             demo=np.repeat(np.arange(len(steps)), steps), metas=json.dumps(metas),
             **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]},
             **{k: np.stack([c[k] for c in cams]) for k in cams[0]})
    (out / "pictures.tmp").replace(out / "pictures.bin")


def valid_steps(pushed, learn, t, end, horizon):
    """Which of the actions t, t+1, ... may be learned from the picture at t.

    The action after a push corrects that push. Nobody can see it coming at time t, so the chunk ends there.
    It also ends where the teacher starts to do something wrong on purpose.
    """
    n = min(horizon, end - t)
    ok = np.zeros(horizon, bool)
    ok[:n] = np.cumsum(np.r_[False, pushed[t:t + n - 1]] | ~learn[t:t + n]) == 0
    return ok


def long_waits(action, demo, most: int = 5):
    """Steps that only wait, after the first `most` of them. Nothing changes in the pictures any more, so a policy that
    looks at one moment cannot learn from them when the waiting ends; it would wait for ever."""
    still = (np.abs(action[:, :6]) < 1e-6).all(1)
    same = np.r_[False, (action[1:, 6] == action[:-1, 6]) & (demo[1:] == demo[:-1]) & still[:-1]]
    start = np.flatnonzero(~(still & same))                         # every wait begins at one of these
    count = np.arange(len(still)) - start[np.searchsorted(start, np.arange(len(still)), side="right") - 1]
    return still & (count >= most)


def old_miss(meta) -> bool:
    """Early second-try demos open the fingers beside the object and then go up. That looks just like the moment before a
    grasp, so the policy learned to go up and down for ever. Since format 4 the fingers stay closed on the way up."""
    return bool(meta.get("miss")) and meta["format"] < 4


class Order(torch.utils.data.Sampler):
    """The batches of a whole training, one round after the other, each round shuffled anew.

    The order depends only on the seed, so a stopped training can continue with exactly the batch that was next.
    """

    def __init__(self, n, batch, seed, start, stop):
        self.n, self.batch, self.seed, self.start, self.stop = n, min(batch, n), seed, start, stop

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        per_round, now = self.n // self.batch, -1
        for step in range(self.start, self.stop):
            r, i = divmod(step, per_round)
            if r != now:
                now, order = r, torch.randperm(self.n, generator=torch.Generator().manual_seed(1_000_003 * self.seed + r))
            yield order[i * self.batch:(i + 1) * self.batch].tolist()


class Demos(torch.utils.data.Dataset):
    """One example per step. part: train, val (every 50th demo, by seed) or all.

    without: (object, destination, relation) combinations that must not be used, see held_out.py.
    """

    def __init__(self, folder, part: str = "train", horizon: int = 16, without=()):
        """folder: one packed folder or a list of them."""
        folders = [Path(f) for f in (folder if isinstance(folder, (list, tuple)) else [folder])]
        self.folders, self.horizon, self.files = folders, horizon, None
        parts, self.metas, self.starts, demos, steps = [], [], [], 0, [0]
        for f in folders:
            with np.load(f / "steps.npz") as z:
                z = {k: z[k] for k in z.files}
            self.metas += json.loads(str(z.pop("metas")))
            z.setdefault("learn", np.ones(len(z["demo"]), bool))
            self.starts.append(z.pop("start")), z.pop("first")
            z["demo"] = z["demo"] + demos
            demos, steps = len(self.metas), steps + [steps[-1] + len(z["demo"])]
            parts.append(z)
        self.z = {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}
        self.begins = np.array(steps)                                          # first step of every folder
        self.path = np.c_[self.z["hand_pos"], self.z["grip"]].astype(np.float32)       # of all steps, for the memory
        self.path_first = np.searchsorted(self.z["demo"], np.arange(demos + 1))
        self.picture = np.flatnonzero(~long_waits(self.z["action"], self.z["demo"]))      # the steps that are used
        for k in (*NUMBERS, "learn", "pushed", "demo"):
            self.z[k] = self.z[k][self.picture]
        self.z["first"] = np.searchsorted(self.z["demo"], np.arange(demos + 1))
        val = np.array([m["seed"] % 50 == 0 for m in self.metas])
        chosen = np.ones(len(val), bool) if part == "all" else val if part == "val" else ~val
        chosen = chosen & ~np.array([old_miss(m) for m in self.metas])
        if without:
            chosen = chosen & ~np.array([tuple(m["words"]) in set(without) for m in self.metas])
        self.demos = np.flatnonzero(chosen)
        self.steps = np.flatnonzero(chosen[self.z["demo"]] & self.z["learn"])

    def __len__(self):
        return len(self.steps)

    def _picture(self, step, cam):
        if self.files is None:                               # opened in each worker process
            self.files = [np.memmap(f / "pictures.bin", np.uint8, "r") for f in self.folders]
        n = np.searchsorted(self.begins, step, side="right") - 1
        i = 2 * (step - self.begins[n]) + cam
        a, b = self.starts[n][i:i + 2]
        return torch.from_numpy(np.array(Image.open(io.BytesIO(self.files[n][a:b].tobytes())))).permute(2, 0, 1)

    def __getitem__(self, i):
        z, t = self.z, self.steps[i]
        d = z["demo"][t]
        end = z["first"][d + 1]
        valid = valid_steps(z["pushed"], z["learn"], t, end, self.horizon)
        actions = np.zeros((self.horizon, z["action"].shape[1]), np.float32)
        n = min(self.horizon, end - t)
        actions[:n] = z["action"][t:t + n]
        return dict(
            scene=self._picture(self.picture[t], 0), wrist=self._picture(self.picture[t], 1), command=self.metas[d]["command"],
            past=look_back(self.path, self.picture[t], self.path_first[d]),
            hand_pos=z["hand_pos"][t], hand_rot=z["hand_rot"][t], grip=np.float32(z["grip"][t]),
            scene_K=z["scene_cam_K"][d], scene_pos=z["scene_cam_pos"][d], scene_rot=z["scene_cam_rot"][d],
            wrist_K=z["wrist_cam_K"][d], wrist_pos=z["wrist_cam_pos"][t], wrist_rot=z["wrist_cam_rot"][t],
            points=np.stack([z["target_pos"][t], z["dest_pos"][t]]), actions=actions, valid=valid)

    def action_scale(self):
        """Mean and spread of the actions. Hardly used directions are not blown up; the grip stays -1 / 1."""
        a = self.z["action"][self.steps]
        mean, std = a.mean(0), a.std(0).clip(0.1)
        mean[-1], std[-1] = 0, 1
        return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
