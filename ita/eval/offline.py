"""Offline metrics on held-out demonstrations: how close a predicted action chunk is to the expert's.

These are computed before any simulator rollout (Deliverable 2). They do not replace the task success
rate measured in the simulator (Step 11), but they are cheap, deterministic and compare models fairly.

Reported, over the valid (non-padded) steps of every validation sample:
    l1_norm        mean |pred - target| in normalised units ([-1, 1] per dimension), all 7 dims
    l1_pos, l1_rot mean |pred - target| in raw dataset units for dims 0-2 and 3-5
    grip_acc       share of steps where the predicted gripper command has the right sign (open / close)
    l1_exec        l1_norm over the first `execute_steps` (8) steps only, the part actually executed
    l1_per_step    l1_norm for each of the H future steps (error growth with the prediction horizon)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ita.data.dataset import ChunkDataset


@torch.no_grad()
def evaluate(predict: Callable[[dict], torch.Tensor], ds: ChunkDataset, batch_size: int = 1024,
             device: str | torch.device = "cuda", execute_steps: int = 8) -> dict:
    """`predict(batch) -> (B, H, 7)` normalised actions. Returns the metrics described above."""
    H = ds.horizon
    lo, hi = ds.action_norm.min.to(device), ds.action_norm.max.to(device)
    scale = (hi - lo) / 2                                       # raw = (norm + 1) * scale + lo
    s = {k: torch.zeros(H, device=device) for k in ("l1", "pos", "rot", "grip", "n")}
    per_task: dict[int, list] = {}
    for b in ds.iter_batches(batch_size, shuffle=False, device=device):
        pred, tgt, m = predict(b), b["actions"], b["action_mask"]
        err = (pred - tgt).abs()                                # (B, H, 7) normalised
        raw = err * scale
        s["l1"] += (err.mean(-1) * m).sum(0)
        s["pos"] += (raw[..., :3].mean(-1) * m).sum(0)
        s["rot"] += (raw[..., 3:6].mean(-1) * m).sum(0)
        s["grip"] += ((torch.sign(pred[..., 6]) == torch.sign(tgt[..., 6])).float() * m).sum(0)
        s["n"] += m.sum(0)
        per = (err.mean(-1) * m).sum(1) / m.sum(1)
        for t, e in zip(b["task_index"].tolist(), per.tolist()):
            per_task.setdefault(t, []).append(e)
    n = s["n"]
    tot = lambda k: float(s[k].sum() / n.sum())                 # noqa: E731
    return {
        "l1_norm": tot("l1"), "l1_pos": tot("pos"), "l1_rot": tot("rot"), "grip_acc": tot("grip"),
        "l1_exec": float(s["l1"][:execute_steps].sum() / n[:execute_steps].sum()),
        "l1_per_step": (s["l1"] / n).tolist(),
        "l1_per_task": {t: float(np.mean(v)) for t, v in sorted(per_task.items())},
        "n_samples": len(ds),
    }


def mean_action_predictor(train_ds: ChunkDataset, device="cuda"):
    """Reference 1: always predict the average training action (ignores the observation)."""
    mean = train_ds.action.mean(0).to(device)
    return lambda b: mean.expand(b["actions"].shape)


def hold_previous_predictor():
    """Reference 2: repeat the previous expert action a_{t-1} for the whole chunk. A strong, unfair
    reference (it is given the true previous action), showing how smooth the demonstrations are."""
    return lambda b: b["prev_action"][:, None].expand(b["actions"].shape)
