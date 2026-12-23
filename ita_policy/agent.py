"""Everything between raw observations and the policy: encoders, camera rays and hand state in one place.

Training and the robot use this same code, so the model can never see something different later.
"""
import numpy as np
import torch

from ita_policy.encoders import Eyes, Reader
from ita_policy.model import Policy, hand_state, point_rays


def part_to_do(chunk, steps: int = 8, still: float = 0.05):
    """The actions of a chunk to carry out before looking again.

    A chunk can start with waiting, for example until the fingers are closed. If all of `steps` were waiting, the next
    look would show the same picture and give the same plan again, without end. Then the whole chunk is done.
    """
    waiting = (np.abs(chunk[:steps, :6]) < still).all() and len(set(chunk[:steps, 6] > 0)) == 1
    return chunk if waiting else chunk[:steps]


class Agent:
    def __init__(self, policy: Policy, device="cuda"):
        self.policy, self.device = policy.to(device), device
        self.eyes, self.reader = Eyes(policy.c.vision).to(device), Reader(device)
        self.amp = torch.autocast("cuda", torch.bfloat16, enabled=str(device).startswith("cuda"))

    def prepare(self, b, change=None):
        """b: a batch as made by data.Demos. change: optional function that varies the pictures and
        the lens numbers K that belong to them (training only)."""
        b = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
        pictures = torch.cat([b["scene"], b["wrist"]])
        if change is not None:
            pictures, K = change(pictures, torch.cat([b["scene_K"], b["wrist_K"]]))
            b["scene_K"], b["wrist_K"] = K.chunk(2)
        with torch.no_grad(), self.amp:
            seen = self.eyes(pictures)
        scene, wrist = seen.float().chunk(2)
        words, keep = self.reader(b["command"])
        o = dict(scene=scene, wrist=wrist, words=words, keep=keep,
                 state=hand_state(b["hand_pos"], b["hand_rot"], b["grip"]))
        for c in ("scene", "wrist"):
            o[c + "_ray"] = point_rays(b[c + "_K"], b[c + "_pos"], b[c + "_rot"], b[c].shape[-2:])
        return o, b

    @torch.no_grad()
    def act(self, observations: list[dict], cameras: list[dict]):
        """observations: from HouseEnv; cameras: {"scene": camera_info, "wrist": camera_info} for each of them."""
        b = {c: torch.from_numpy(np.stack([o[c] for o in observations])).permute(0, 3, 1, 2) for c in ("scene", "wrist")}
        b.update({k: torch.tensor(np.stack([o[k] for o in observations]), dtype=torch.float32)
                  for k in ("hand_pos", "hand_rot", "grip")})
        for c in ("scene", "wrist"):
            for k in ("K", "pos", "rot"):
                b[f"{c}_{k}"] = torch.tensor(np.stack([x[c][k] for x in cameras]), dtype=torch.float32)
        o, _ = self.prepare(dict(b, command=[o["command"] for o in observations]))
        with self.amp:
            actions, found = self.policy.act(o)
        return actions.float().cpu().numpy(), found.float().cpu().numpy()
