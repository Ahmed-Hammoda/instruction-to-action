"""Data-quality checks on the raw dataset and on the feature cache (Deliverable 2, "cleaning").

`episode_report(lowdim)` gives one row per episode with every check, `summarize(report)` the counts,
`cache_report(cache_dir, lowdim)` verifies that the cache matches the raw data frame for frame.
The checks only REPORT; what we do about each finding is decided and documented in the notebook.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ita.data.embed import SUITE_TASKS

IDLE_EPS = 1e-3   # an action whose 6 motion dims are all below this (in raw units) does not move the arm


def suite_of(task_index: int) -> str:
    return next(s for s, r in SUITE_TASKS.items() if task_index in r)


def episode_report(lowdim: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for ep, d in sorted(lowdim.items()):
        s, a = d["state"], d["action"]
        motion = np.abs(a[:, :6]).max(1)
        idle = motion < IDLE_EPS
        lead = int(np.argmax(~idle)) if (~idle).any() else len(a)            # idle frames at the start
        rows.append({
            "episode": ep, "task": d["task_index"], "suite": suite_of(d["task_index"]), "length": len(a),
            "nonfinite_state": int((~np.isfinite(s)).sum()), "nonfinite_action": int((~np.isfinite(a)).sum()),
            "gripper_not_pm1": int((~np.isin(a[:, 6], (-1.0, 1.0))).sum()),
            "action_abs_max": float(np.abs(a[:, :6]).max()),
            "idle_frames": int(idle.sum()), "idle_leading": lead,
            "gripper_switches": int((np.diff(a[:, 6]) != 0).sum()),
            "hash": hashlib.md5(a.tobytes()).hexdigest(),
        })
    df = pd.DataFrame(rows).set_index("episode")
    df["duplicate_of"] = df.groupby("hash")["hash"].transform(lambda h: h.index.min())
    df.loc[df["duplicate_of"] == df.index, "duplicate_of"] = -1
    # length outliers per task: more than 3 robust standard deviations (MAD) from the task median
    med = df.groupby("task")["length"].transform("median")
    mad = df.groupby("task")["length"].transform(lambda x: (x - x.median()).abs().median()) * 1.4826
    df["length_z"] = (df["length"] - med) / mad.clip(lower=1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    checks = {
        "episodes": len(df),
        "frames": int(df["length"].sum()),
        "non-finite state values": int(df["nonfinite_state"].sum()),
        "non-finite action values": int(df["nonfinite_action"].sum()),
        "gripper actions not exactly -1/+1": int(df["gripper_not_pm1"].sum()),
        "motion actions outside [-1, 1]": int((df["action_abs_max"] > 1).sum()),
        "duplicate episodes (identical action sequence)": int((df["duplicate_of"] >= 0).sum()),
        "idle frames (no arm motion)": int(df["idle_frames"].sum()),
        "  of which at the episode start": int(df["idle_leading"].sum()),
        "episodes with a gripper that never closes": int((df["gripper_switches"] == 0).sum()),
        "episode-length outliers (|robust z| > 3 within task)": int((df["length_z"].abs() > 3).sum()),
    }
    return pd.DataFrame({"value": checks})


def cache_report(cache_dir: str | Path, lowdim: dict[int, dict], episodes: list[int] | None = None) -> pd.DataFrame:
    """Per cached episode: frame counts match the raw data, features finite, raw state/action identical."""
    cache = Path(os.path.expanduser(str(cache_dir)))
    meta = json.loads((cache / "meta.json").read_text())
    V = meta["n_aug_views"]
    rows = []
    for ep in (sorted(lowdim) if episodes is None else episodes):
        path = cache / "episodes" / f"ep{ep:04d}.npz"
        if not path.exists():
            rows.append({"episode": ep, "ok": False, "problem": "missing"})
            continue
        with np.load(path) as z:
            T = len(lowdim[ep]["action"])
            problems = []
            for cam in ("scene", "wrist"):
                if z[cam].shape != (T, V, 384):
                    problems.append(f"{cam} shape {z[cam].shape}")
                elif not np.isfinite(z[cam]).all():
                    problems.append(f"{cam} non-finite")
            if not np.array_equal(z["action"], lowdim[ep]["action"]) or not np.array_equal(z["state"], lowdim[ep]["state"]):
                problems.append("state/action differ from parquet")
            if int(z["task_index"]) != lowdim[ep]["task_index"]:
                problems.append("task_index differs")
        rows.append({"episode": ep, "ok": not problems, "problem": "; ".join(problems)})
    return pd.DataFrame(rows).set_index("episode")
