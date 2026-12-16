"""Training pairs: (observation history, 16-step future action chunk), read from the feature cache.

One sample at frame t of an episode:

    obs = {
        "img_scene": (T_o, 384)   cached DINOv2 features of the scene camera, frames t-T_o+1 .. t
        "img_wrist": (T_o, 384)   cached DINOv2 features of the wrist camera
        "state":     (T_o, 8)     normalised robot state
        "lang":      (512,)       cached CLIP text feature of the episode instruction
    }
    actions     (H, 7)            normalised actions t .. t+H-1   (H = action_horizon = 16)
    action_mask (H,)              1 for real future steps, 0 for padding past the episode end

Rules:
  * Never cross episode boundaries. At the start of an episode repeat the first frame (pad left);
    near the end repeat the last action (pad right) and mark those steps 0 in `action_mask`.
  * Train/validation split is done by EPISODE, not by frame (`split_episodes`), stratified per task.
  * Training picks one of the `n_aug_views` cached views at random per sample and camera (the same view
    for the whole history); validation always uses view 0, the clean image, exactly as at evaluation.
  * States and actions are min-max normalised to [-1, 1] with the dataset statistics stored in the
    cache's meta.json, the same numbers the simulator evaluation will use.

Phase 5 (`lang_bank`, see ita/data/language.py): the instruction comes from the bank of encoded variants instead of
lang.npz. Training picks, per sample, the original sentence with probability `p_orig`, otherwise a random rewording
/ typo variant; validation always uses the original. The obs dict then also holds
    "lang_tokens": (L, 512) CLIP word-piece states, "lang_mask": (L,) True = real word piece.

Phase 6, Step 30 (`skills`, see ita/data/skills.py): every pick-and-place demo ALSO appears cut into skill pieces
("pick up the bowl" frames start..lift, "place it on the stove" frames lift..release+8). A sample is then a triple
(frame, sentence row, end): the normal samples use the task's sentence and the episode end; a skill sample uses the
skill sentence's row of the bank (rows after the 113 tasks) and the piece end. Future actions past `end` are padded and
masked exactly like past the episode end, so a skill sentence is only trained on its own piece. The observation history
may reach back before the piece (it is real history of the same demo).

All episodes are held in memory as flat tensors (LIBERO-Goal: ~53k frames, ~330 MB), so a whole batch
is gathered with a few index operations (`ChunkDataset.batch`) instead of one Python call per sample.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ita.data.embed import load_episode
from ita.data.normalization import MinMaxNormalizer

NOOP_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)   # gripper open, no motion


def load_normalizers(cache_dir: str | Path) -> tuple[MinMaxNormalizer, MinMaxNormalizer]:
    """(state_normalizer, action_normalizer) from the dataset statistics in <cache_dir>/meta.json."""
    meta = json.loads((Path(os.path.expanduser(str(cache_dir))) / "meta.json").read_text())
    return (MinMaxNormalizer.from_lerobot_stats(meta["stats"], "observation.state"),
            MinMaxNormalizer.from_lerobot_stats(meta["stats"], "action"))


def split_episodes(episode_ids: list[int], task_of: dict[int, int], val_fraction: float = 0.1,
                   seed: int = 42) -> tuple[list[int], list[int]]:
    """Episode-level train/val split, stratified by task: each task gives round(val_fraction * n) >= 1
    of its episodes to validation, so every task is measured and no frame of a val episode is trained on."""
    rng = np.random.default_rng(seed)
    by_task: dict[int, list[int]] = {}
    for ep in sorted(episode_ids):
        by_task.setdefault(task_of[ep], []).append(ep)
    train, val = [], []
    for task in sorted(by_task):
        eps = rng.permutation(by_task[task]).tolist()
        n_val = max(1, round(val_fraction * len(eps)))
        val += eps[:n_val]
        train += eps[n_val:]
    return sorted(train), sorted(val)


class ChunkDataset(Dataset):
    def __init__(self, cache_dir: str, episode_ids: list[int], obs_history: int = 2,
                 action_horizon: int = 16, train: bool = True, lang_bank: dict | None = None, p_orig: float = 0.3,
                 skills: list[dict] | None = None, skill_rows: dict[str, int] | None = None, full: bool = True):
        cache = Path(os.path.expanduser(str(cache_dir)))
        self.obs_history, self.horizon, self.train = obs_history, action_horizon, train
        self.bank, self.p_orig = lang_bank, p_orig                     # shared between train and val datasets
        self.state_norm, self.action_norm = load_normalizers(cache)
        self.lang_table = torch.from_numpy(np.load(cache / "lang.npz")["emb"]).float()     # (40, 512)

        scene, wrist, state, action, task, ep_of, start, end = [], [], [], [], [], [], [], []
        n, first = 0, {}                                                  # episode -> its first global frame
        for ep in episode_ids:
            d = load_episode(cache, ep)
            T = len(d["action"])
            first[int(ep)] = n
            sc, wr = d["scene"], d["wrist"]
            if scene and sc.shape[1] < scene[0].shape[1]:     # Step 34: generated demos store 2 of the 4 views
                reps = -(-scene[0].shape[1] // sc.shape[1])    # (clean + 1 augmented) to save disk: repeat them
                sc = np.tile(sc, (1, reps, 1))[:, : scene[0].shape[1]]
                wr = np.tile(wr, (1, reps, 1))[:, : scene[0].shape[1]]
            scene.append(sc); wrist.append(wr)
            state.append(d["state"]); action.append(d["action"])
            task.append(np.full(T, int(d["task_index"]))); ep_of.append(np.full(T, ep))
            start.append(np.full(T, n)); end.append(np.full(T, n + T))
            n += T
        self.episode_ids = list(episode_ids)
        self.scene = torch.from_numpy(np.concatenate(scene))                  # (N, V, 384) fp16
        self.wrist = torch.from_numpy(np.concatenate(wrist))
        self.n_views = self.scene.shape[1]
        self.raw_action = torch.from_numpy(np.concatenate(action))            # (N, 7) raw, for metrics
        self.state = self.state_norm.normalize(torch.from_numpy(np.concatenate(state)))
        self.action = self.action_norm.normalize(self.raw_action)
        self.noop = self.action_norm.normalize(torch.from_numpy(NOOP_ACTION))
        self.task = torch.from_numpy(np.concatenate(task))
        self.ep_of = torch.from_numpy(np.concatenate(ep_of))
        self.start = torch.from_numpy(np.concatenate(start))
        self.end = torch.from_numpy(np.concatenate(end))

        # Samples (frame, sentence row, end). full: every frame with its task's sentence (indices 0..N-1 = frames).
        n_frames = len(self.action)
        idx, row, stop = ([torch.arange(n_frames)], [self.task.clone()], [self.end.clone()]) if full else ([], [], [])
        self.n_skill = 0
        if skills:
            assert lang_bank is not None and skill_rows is not None, "skill sentences need the skill bank"
            for seg in skills:
                n0 = first.get(int(seg["episode"]))
                if n0 is None:                                         # episode not in this split
                    continue
                L = seg["end"] - seg["start"]
                idx.append(torch.arange(n0 + seg["start"], n0 + seg["end"]))
                row.append(torch.full((L,), skill_rows[seg["text"]], dtype=self.task.dtype))
                stop.append(torch.full((L,), n0 + seg["end"], dtype=self.end.dtype))
                self.n_skill += L
        self.s_idx, self.s_row, self.s_end = torch.cat(idx), torch.cat(row), torch.cat(stop)

    def __len__(self) -> int:
        return len(self.s_idx)

    def __getitem__(self, idx: int) -> dict:
        b = self.batch(torch.tensor([idx]))
        return {k: ({kk: vv[0] for kk, vv in v.items()} if isinstance(v, dict) else v[0]) for k, v in b.items()}

    def to(self, device: str | torch.device) -> "ChunkDataset":
        """Keep every tensor of the dataset (and the shared language bank) on `device`, so batches are gathered
        there. Used on the lab server (`--data-on-gpu`): the batches are then built by the GPU instead of the
        CPU, which was the bottleneck. Random numbers still come from the CPU generator, so the samples, views
        and sentence variants are the same as without it. The normalizers stay on the CPU."""
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
        if self.bank is not None:              # shared dict: moving it once moves it for every dataset using it
            for k, v in self.bank.items():
                if torch.is_tensor(v):
                    self.bank[k] = v.to(device)
        return self

    def batch(self, idx: torch.Tensor, generator: torch.Generator | None = None) -> dict:
        """Gather a batch by sample index (B,) -> dict of batched tensors. With full=True, sample i < N is frame i."""
        dev = self.action.device               # CPU, or the GPU after .to("cuda")
        sample = torch.as_tensor(idx, dtype=torch.long).to(dev)
        idx, row, end = self.s_idx[sample], self.s_row[sample], self.s_end[sample]   # frame, sentence row, end
        B, start = len(idx), self.start[idx]
        # History frames t-T_o+1 .. t, clamped to the episode start (pad left by repeating frame 0).
        back = torch.arange(self.obs_history - 1, -1, -1, device=dev)
        hist = torch.maximum(idx[:, None] - back[None], start[:, None])                # (B, T_o)
        # Future actions t .. t+H-1, clamped to the episode end (pad right by repeating the last action).
        fut = idx[:, None] + torch.arange(self.horizon, device=dev)[None]                # (B, H)
        mask = (fut < end[:, None]).float()
        fut = torch.minimum(fut, end[:, None] - 1)

        if self.train:   # one random view per sample and camera, kept for the whole history
            vs = torch.randint(self.n_views, (B, 1), generator=generator).to(dev).expand(-1, self.obs_history)
            vw = torch.randint(self.n_views, (B, 1), generator=generator).to(dev).expand(-1, self.obs_history)
        else:            # clean view, as at evaluation
            vs = vw = torch.zeros(B, self.obs_history, dtype=torch.long, device=dev)
        prev = torch.where((idx > start)[:, None], self.action[(idx - 1).clamp_min(0)], self.noop[None])
        obs = {
            "img_scene": self.scene[hist, vs].float(),              # (B, T_o, 384)
            "img_wrist": self.wrist[hist, vw].float(),
            "state": self.state[hist],                              # (B, T_o, 8)
        }
        if self.bank is None:
            obs["lang"] = self.lang_table[self.task[idx]]           # (B, 512)
        else:                                   # Phase 5: a variant of the sentence, word by word
            task = row                                              # task sentence or skill sentence
            if self.train:
                V = self.bank["pooled"].shape[1]
                v = torch.randint(1, V, (B,), generator=generator)
                v = torch.where(torch.rand(B, generator=generator) < self.p_orig, 0, v).to(dev)
            else:
                v = torch.zeros(B, dtype=torch.long, device=dev)
            obs["lang"] = self.bank["pooled"][task, v]                       # (B, 512)
            obs["lang_tokens"] = self.bank["tokens"][task, v].float()        # (B, L, 512)
            obs["lang_mask"] = self.bank["mask"][task, v]                    # (B, L)
        return {
            "obs": obs,
            "actions": self.action[fut],                            # (B, H, 7)
            "action_mask": mask,                                    # (B, H)
            "prev_action": prev,                                    # (B, 7) a_{t-1}; only for a reference baseline
            "task_index": self.task[idx],
            "lang_row": row,
            "episode_index": self.ep_of[idx],
            "frame_index": idx - start,
        }

    def oversample(self, episodes: set[int], factor: int) -> None:
        """Training only: the frames of `episodes` appear `factor` times per epoch (e.g. the Long tasks, which are
        10 of 129 tasks), every other frame once. factor 1 = normal. Several calls add up (Step 34: Long x3 AND the
        generated demos x N)."""
        mask = torch.tensor([int(e) in episodes for e in self.ep_of[self.s_idx].tolist()])
        new = mask.nonzero().flatten().repeat(max(factor, 1) - 1)
        old = getattr(self, "extra", None)
        self.extra = new if old is None else torch.cat([old.cpu(), new])

    def set_skill_share(self, share: float) -> None:
        """Training only (Step 33 B): each epoch uses ALL full-sentence samples but only a random part of the skill
        samples, so that skill samples are `share` of the epoch (e.g. 0.25 instead of 0.41 with every piece).
        A new random part is drawn every epoch, so over the training every piece is still seen."""
        assert self.n_skill and 0 < share < 1, "needs skill samples and 0 < share < 1"
        n_full = len(self) - self.n_skill
        self.n_skill_epoch = min(self.n_skill, round(share / (1 - share) * n_full))

    def epoch_len(self) -> int:
        n = len(self) - self.n_skill + getattr(self, "n_skill_epoch", self.n_skill)
        return n + len(getattr(self, "extra", []))

    def iter_batches(self, batch_size: int, shuffle: bool, generator: torch.Generator | None = None,
                     device: str | torch.device = "cpu"):
        """Yield batches covering every frame once (an epoch; oversampled frames several times), moved to `device`."""
        extra = getattr(self, "extra", None)
        k = getattr(self, "n_skill_epoch", None)
        if shuffle and k is not None:   # all full samples (0..n_full-1) + a random part of the skill samples
            n_full = len(self) - self.n_skill
            idx = [torch.arange(n_full), n_full + torch.randperm(self.n_skill, generator=generator)[:k]]
            if extra is not None and len(extra):
                idx.append(extra.cpu())
            idx = torch.cat(idx)
            order = idx[torch.randperm(len(idx), generator=generator)]
        elif shuffle and extra is not None and len(extra):
            idx = torch.cat([torch.arange(len(self)), extra.cpu()])
            order = idx[torch.randperm(len(idx), generator=generator)]
        else:
            order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        for i in range(0, len(order), batch_size):
            yield to_device(self.batch(order[i:i + batch_size], generator), device)


def to_device(batch: dict, device: str | torch.device) -> dict:
    return {k: (to_device(v, device) if isinstance(v, dict) else v.to(device, non_blocking=True))
            for k, v in batch.items()}
