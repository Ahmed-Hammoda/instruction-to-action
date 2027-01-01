"""Demos -> training examples.

`pack` puts all demos of a folder into two files, because reading single pictures out of thousands of videos is slow:
    pictures.bin   every picture as JPEG, one behind the other
    steps.npz      where each picture starts, and the numbers of every step

With videos=True there is no pictures.bin: the pictures are read out of the videos of the demos, which must stay where they
are (videos.json). That needs no extra disk and loses nothing, but about ten times more work of the processor per picture.
"""
import io
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ita_policy.model import look_back

CAMS = ("scene", "wrist")
NUMBERS = ("hand_pos", "hand_rot", "grip", "action", "target_pos", "dest_pos", "wrist_cam_pos", "wrist_cam_rot")


def video_frame(file, t):
    """Picture t of a video as (H, W, 3)."""
    import decord
    return decord.VideoReader(str(file), ctx=decord.cpu(0), num_threads=1)[int(t)].asnumpy()


def _read_demo(path, quality=92, videos=False):
    from ita_sim.record import load_demo
    d = load_demo(path, images=not videos)
    jpg = []
    for t in range(0 if videos else d["meta"]["steps"]):
        for c in CAMS:
            b = io.BytesIO()
            Image.fromarray(d[c][t]).save(b, "JPEG", quality=quality)
            jpg.append(b.getvalue())
    rows = {k: d[k] for k in NUMBERS}
    rows["belt"] = d["belt"] if "belt" in d else np.zeros((len(d["action"]), 3), np.float32)
    if "all_pos" in d:
        rows["all_pos"] = d["all_pos"]
    rows["learn"] = d["learn"] > 0 if "learn" in d else np.ones(len(d["action"]), bool)
    rows["pushed"] = np.abs(d["action"] - d["executed"]).max(1) > 1e-6
    cam = {k: d[k].astype(np.float32) for k in ("scene_cam_K", "scene_cam_pos", "scene_cam_rot", "wrist_cam_K")}
    return jpg, rows, cam, d["meta"]


def pack(demos, out, workers: int = 4, quality: int = 92, videos: bool = False):
    """demos: folders of clean demos."""
    import multiprocessing as mp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    size, rows, cams, metas, at = [], [], [], [], 0
    with open(out / "pictures.tmp", "wb") as f, mp.get_context("spawn").Pool(workers) as pool:
        for i, (jpg, r, cam, meta) in enumerate(pool.imap(partial(_read_demo, quality=quality, videos=videos), demos, chunksize=4)):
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
    if videos:
        (out / "pictures.tmp").unlink()
        (out / "videos.json").write_text(json.dumps([Path(os.path.relpath(d, out)).as_posix() for d in demos]))
    else:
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


def blind_wait(meta) -> bool:
    """Older demos of feeding the belt wait above the box, where nothing shows when the waiting ends."""
    return meta.get("case") == "feed" and meta.get("format", 0) < 11


def long_waits(action, demo, most: int = 5, belt=None):
    """belt: with a running belt the pictures do change, so waiting for the next part is worth learning.

    Steps that only wait, after the first `most` of them. Nothing changes in the pictures any more, so a policy that
    looks at one moment cannot learn from them when the waiting ends; it would wait for ever."""
    still = (np.abs(action[:, :6]) < 1e-6).all(1)
    same = np.r_[False, (action[1:, 6] == action[:-1, 6]) & (demo[1:] == demo[:-1]) & still[:-1]]
    start = np.flatnonzero(~(still & same))                         # every wait begins at one of these
    count = np.arange(len(still)) - start[np.searchsorted(start, np.arange(len(still)), side="right") - 1]
    return still & (count >= most) & (True if belt is None else np.abs(belt).max(1) < 1e-4)


def missing_turn(hand_rot, closes, demo):
    """For every step the angle in radians by which the hand still turns before the fingers close or open next."""
    last = np.flatnonzero(np.r_[(closes[1:] != closes[:-1]) | (demo[1:] != demo[:-1]), True])      # last step before a change
    then = hand_rot[last[np.searchsorted(last, np.arange(len(demo)))]]
    R = then @ hand_rot.transpose(0, 2, 1)
    return np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1]).astype(np.float32)


def next_point(hand_pos, closes, learn, demo):
    """For every step the place of the hand (3,) where the fingers close or open next: the exact hole, not only the rack.
    When they do not move again, it is the lowest place the hand still goes down to, like on a button. nan: there is none,
    or the hand goes there by mistake."""
    n = len(demo)
    ends = np.r_[demo[1:] != demo[:-1], True]
    change = np.r_[(closes[1:] != closes[:-1]) & ~ends[:-1], False]                                # the fingers move at the next step
    last = np.flatnonzero(change | ends)
    stop = last[np.searchsorted(last, np.arange(n))]
    at = np.minimum(stop + 1, n - 1)
    out = np.where((change[stop] & learn[at])[:, None], hand_pos[at], np.nan)
    # For the rest the lowest step from here to the end. Read backwards; every part lies far below the one before it, so the minimum starts anew.
    z = hand_pos[::-1, 2].astype(np.float64) - 100.0 * np.cumsum(np.r_[False, stop[::-1][1:] != stop[::-1][:-1]])
    new = np.r_[True, z[1:] < np.minimum.accumulate(z)[:-1]]
    low = (n - 1 - np.maximum.accumulate(np.where(new, np.arange(n), 0)))[::-1]
    down = ~change[stop] & (hand_pos[:, 2] - hand_pos[low, 2] > 0.01) & learn[low]
    return np.where(down[:, None], hand_pos[low], out).astype(np.float32)


def finished(demo, metas):
    """For every step: is the task done in this picture? 1 yes, 0 no, -1 unclear. A demo ends when the goal was true for
    `hold` steps, so its last pictures show a finished task."""
    first = np.searchsorted(demo, np.arange(len(metas) + 1))
    left = first[demo + 1] - np.arange(len(demo))                              # 1 for the last picture
    hold = np.array([m.get("hold", 5) for m in metas])[demo]
    return np.where(left < hold, 1, np.where(left == hold, -1, 0)).astype(np.int8)


def old_miss(meta) -> bool:
    """Early second-try demos open the fingers beside the object and then go up. That looks just like the moment before a
    grasp, so the policy learned to go up and down for ever. Since format 4 the fingers stay closed on the way up."""
    return bool(meta.get("miss")) and meta["format"] < 4


def short_press(meta) -> bool:
    """Before format 10 the teacher left a button in the very moment the simulator said it was down. Nobody can see that moment, so
    the policy learned to turn back after a few steps, often above the button."""
    return meta.get("case") in ("press", "button") and meta["format"] < 10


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
    turns: examples in which the hand has to turn now, and by more than 20 degrees, come this many times in every round.
    early_turns: the same number for turns far away from the object, where the direction can hardly be seen (None: like turns,
    0: leave them out). The demos of the lesson "turn" show the turn above the object.
    fixes: the few steps in which the hand goes sideways from beside a place to it (meta "fixes") come this many times.
    firm: leave out the demos in which a button is not held, see short_press.
    repeat: one number per folder, all its examples come so many times.
    objects: file of scripts/v2_objects.py, or "saved" when all demos are new enough to know their objects. With it every example also has a question about the same pictures: another
    sentence of the training demos (`sentences`) that fits what is on the table, and the points it means.
    """

    def __init__(self, folder, part: str = "train", horizon: int = 16, without=(), turns: int = 1, early_turns: int | None = None, objects="", repeat=(), fixes: int = 1, firm: bool = False):
        """folder: one packed folder or a list of them."""
        folders = [Path(f) for f in (folder if isinstance(folder, (list, tuple)) else [folder])]
        self.folders, self.horizon, self.files = folders, horizon, None
        parts, self.metas, self.starts, demos, steps = [], [], [], 0, [0]
        self.videos = []                                                       # per demo: its folder, or None when its pictures are in pictures.bin
        self.all_pos = []                                                      # per folder: all objects at every step, or None
        for f in folders:
            with np.load(f / "steps.npz") as z:
                z = {k: z[k] for k in z.files}
            self.metas += json.loads(str(z.pop("metas")))
            z.setdefault("learn", np.ones(len(z["demo"]), bool))
            z.setdefault("belt", np.zeros((len(z["demo"]), 3), np.float32))
            self.starts.append(z.pop("start")), z.pop("first")
            v = f / "videos.json"
            self.videos += [str(f / x) for x in json.loads(v.read_text())] if v.exists() else [None] * (len(self.metas) - demos)
            self.all_pos.append(z.pop("all_pos", None))
            z["demo"] = z["demo"] + demos
            demos, steps = len(self.metas), steps + [steps[-1] + len(z["demo"])]
            parts.append(z)
        self.z = {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}
        self.begins = np.array(steps)                                          # first step of every folder
        self.path = np.c_[self.z["hand_pos"], self.z["grip"]].astype(np.float32)       # of all steps, for the memory
        self.path_first = np.searchsorted(self.z["demo"], np.arange(demos + 1))
        self.z["finished"] = finished(self.z["demo"], self.metas)
        self.z["fixing"] = np.zeros(len(self.z["demo"]), bool)
        for first, m in zip(self.path_first, self.metas):
            for a, b in m.get("fixes", ()):
                self.z["fixing"][first + a:first + b] = True
        self._find_objects(objects)
        blind = np.array([blind_wait(m) for m in self.metas])[self.z["demo"]]
        self.picture = np.flatnonzero(~long_waits(self.z["action"], self.z["demo"], belt=np.where(blind[:, None], 0, self.z["belt"])))      # the steps that are used
        for k in (*NUMBERS, "belt", "learn", "pushed", "demo", "finished", "fixing"):
            self.z[k] = self.z[k][self.picture]
        self.z["first"] = np.searchsorted(self.z["demo"], np.arange(demos + 1))
        val = np.array([m["seed"] % 50 == 0 for m in self.metas])
        chosen = np.ones(len(val), bool) if part == "all" else val if part == "val" else ~val
        chosen = chosen & ~np.array([old_miss(m) for m in self.metas])
        if firm:
            chosen = chosen & ~np.array([short_press(m) for m in self.metas])
        if without:
            chosen = chosen & ~np.array([tuple(m["words"]) in set(without) for m in self.metas])
        self.demos, self.fixed, self.sentences = np.flatnonzero(chosen), part != "train", {}
        for d in self.demos if self.table else ():
            if self.metas[d].get("case"):                                      # they only make sense in their own scene
                continue
            self.sentences.setdefault(tuple(self.metas[d]["words"]), set()).add(self.metas[d]["command"])
        self.steps = np.flatnonzero(chosen[self.z["demo"]] & self.z["learn"])
        self.z["turn"] = missing_turn(self.z["hand_rot"], self.z["action"][:, 6] > 0, self.z["demo"])
        self.z["aim"] = next_point(self.z["hand_pos"], self.z["action"][:, 6] > 0, self.z["learn"], self.z["demo"])
        far = np.abs(self.z["turn"]) > np.radians(20)
        above = np.array([m.get("above", m.get("lesson") == "turn") or "taken_at" in m for m in self.metas])[self.z["demo"]]
        if early_turns == 0:
            self.steps = self.steps[~far[self.steps] | above[self.steps]]
        soon = np.minimum(np.arange(len(far)) + horizon // 2, self.z["first"][self.z["demo"] + 1] - 1)
        now = far & (np.abs(self.z["turn"] - self.z["turn"][soon]) > np.radians(10))
        before = np.r_[0, np.where(self.z["learn"], np.abs(self.z["action"][:, 5]), 0)[:-1]]        # the turn command one step ago
        before[self.z["first"][:-1][np.diff(self.z["first"]) > 0]] = 0
        self.turning = np.flatnonzero(now[self.steps])                                             # numbers of examples
        self.beginning = np.flatnonzero((now & (before < 0.05))[self.steps])                       # it has not begun to turn yet
        self.fixing = np.flatnonzero(self.z["fixing"][self.steps])
        self.different = len(self.steps)
        one, turning = self.steps, self.steps[self.turning]
        early = turning[~above[turning]] if early_turns is not None else turning[:0]
        late = turning[above[turning]] if early_turns is not None else turning
        often = [np.tile(late, turns - 1), np.tile(early, max(0, (early_turns or 1) - 1)), np.tile(self.steps[self.fixing], fixes - 1)]
        for n, a, b in zip(repeat, self.begins, self.begins[1:]):
            often.append(np.tile(one[(self.picture[one] >= a) & (self.picture[one] < b)], n - 1))
        self.steps = np.concatenate([one, *often])

    def __len__(self):
        return len(self.steps)

    def _find_objects(self, file):
        """self.table: for every demo the words of all objects, where they stood at the start, and which can be asked for."""
        self.table, rows = [], {}
        if not file:
            return
        for r in map(json.loads, Path(file).read_text().splitlines() if file != "saved" else ()):
            if r["ok"]:
                rows.setdefault(r["seed"], []).append(r)
        for d, m in enumerate(self.metas):
            t, r = self.z["target_pos"][self.path_first[d]], None
            if m.get("case"):                                                  # many of the same kind: nobody could say which one is meant
                self.table.append(None)
                continue
            if "objects" in m:                                                 # saved with the demo
                r = dict(words=m["objects"], at=[t] * len(m["objects"]), pixels=m["pixels"])
            for x in rows.get(m["seed"], ()):                                  # the same seed can be in two folders
                r = x if np.linalg.norm(np.array(x["at"][0]) - t) < 0.002 else r
            if r:
                twins = {"salt shaker", "pepper shaker"} <= set(r["words"])    # nobody can see which is which
                r = r["words"], np.array(r["at"], np.float32), [n >= 40 and not (twins and w.endswith("shaker")) for w, n in zip(r["words"], r["pixels"])]
            self.table.append(r)

    def _ask(self, i, t, d):
        """Another sentence for the same pictures, and the two points it means."""
        own = self.metas[d]["command"], np.stack([self.z["target_pos"][t], self.z["dest_pos"][t]])
        if self.table[d] is None:
            return own
        rng = np.random.default_rng(i if self.fixed else int(torch.randint(2**31, ())))
        words, at, ok = self.table[d]
        here = {w: k for k, (w, o) in enumerate(zip(words, ok)) if o}
        fits = [c for c in self.sentences if c[0] in here and (not c[1] or c[1] in here) and c != tuple(self.metas[d]["words"])]
        one = [c for c in fits if not c[1]]
        fits = one if one and (len(one) == len(fits) or rng.random() < 0.35) else [c for c in fits if c[1]]
        if not fits:
            return own
        c, n = fits[rng.integers(len(fits))], np.searchsorted(self.begins, self.picture[t], side="right") - 1
        if self.all_pos[n] is not None:
            at = self.all_pos[n][self.picture[t] - self.begins[n]]
        else:
            at = at.copy()
            at[0] = self.z["target_pos"][t]                                    # the only one that moves; the place can be pushed a little
            if self.metas[d]["words"][1]:
                at[1] = self.z["dest_pos"][t]
        texts = sorted(self.sentences[c])
        return texts[rng.integers(len(texts))], np.stack([at[here[c[0]]], at[here[c[1]]] if c[1] else np.full(3, np.nan, np.float32)])

    def _picture(self, step, cam, d):
        if self.videos[d]:
            return torch.from_numpy(video_frame(f"{self.videos[d]}/{CAMS[cam]}.mp4", step - self.path_first[d])).permute(2, 0, 1)
        if self.files is None:                               # opened in each worker process
            self.files = [np.memmap(f / "pictures.bin", np.uint8, "r") if (f / "pictures.bin").exists() else None for f in self.folders]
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
        more = dict(zip(("ask", "ask_points"), self._ask(i, t, d))) if self.table else {}
        return dict(
            more, finished=np.float32(z["finished"][t]),
            scene=self._picture(self.picture[t], 0, d), wrist=self._picture(self.picture[t], 1, d), command=self.metas[d]["command"],
            look=np.array(self.metas[d].get("look", (48, 80))),
            belt=z["belt"][t], past=look_back(self.path, self.picture[t], self.path_first[d]),
            hand_pos=z["hand_pos"][t], hand_rot=z["hand_rot"][t], grip=np.float32(z["grip"][t]),
            scene_K=z["scene_cam_K"][d], scene_pos=z["scene_cam_pos"][d], scene_rot=z["scene_cam_rot"][d],
            wrist_K=z["wrist_cam_K"][d], wrist_pos=z["wrist_cam_pos"][t], wrist_rot=z["wrist_cam_rot"][t],
            points=np.stack([z["target_pos"][t], z["dest_pos"][t]]), actions=actions, valid=valid, turn=z["turn"][t], aim=z["aim"][t])

    def action_scale(self):
        """Mean and spread of the actions. Hardly used directions are not blown up; the grip stays -1 / 1."""
        a = self.z["action"][self.steps[:self.different]]
        mean, std = a.mean(0), a.std(0).clip(0.1)
        mean[-1], std[-1] = 0, 1
        return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
