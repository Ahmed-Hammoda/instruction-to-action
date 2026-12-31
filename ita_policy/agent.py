"""Everything between raw observations and the policy: encoders, camera rays and hand state in one place.

Training and the robot use this same code, so the model can never see something different later.
"""
import numpy as np
import torch

from ita_policy.encoders import Eyes, Reader
from ita_policy.model import Policy, hand_state, look_back, point_rays

CLOSE = (120, 160)                       # rows and columns of the part of the hand camera (240 x 320) around the finger tips
FINE = (60, 80)                          # an even closer part: what is right in front of the finger tips and what they hold
FINE_AT = {(48, 80): (100, 120), (88, 104): (95, 165)}                  # where it begins, for every value of ArmKind.look
LOOK = (48, 80)                          # its first row and column with the Robotiq hand; other hands: ita_sim.arms.ArmKind.look


def cut_out(pictures, corner, size=CLOSE):
    """(B, 3, H, W) and the first row and column of every part -> (B, 3, *size)"""
    rows = corner[:, :1] + torch.arange(size[0], device=corner.device)
    cols = corner[:, 1:] + torch.arange(size[1], device=corner.device)
    return pictures.permute(0, 2, 3, 1)[torch.arange(len(pictures), device=corner.device)[:, None, None], rows[:, :, None], cols[:, None]].permute(0, 3, 1, 2)


def part_to_do(chunk, steps: int = 8, still: float = 0.05):
    """The actions of a chunk to carry out before looking again.

    A chunk can start with waiting, for example until the fingers are closed. If all of `steps` were waiting, the next
    look would show the same picture and give the same plan again, without end. Then the whole chunk is done.
    """
    waiting = (np.abs(chunk[:steps, :6]) < still).all() and len(set(chunk[:steps, 6] > 0)) == 1
    return chunk if waiting else chunk[:steps]


class Agent:
    def __init__(self, policy: Policy, device="cuda", close=None, fine=None):
        """close, fine: also prepare these closer looks, when another policy than this one needs them (training)."""
        self.policy, self.device = policy.to(device), device
        self.close = policy.c.close if close is None else close
        self.fine = policy.c.fine if fine is None else fine
        self.eyes, self.reader = Eyes(policy.c.vision).to(device), Reader(device)
        self.amp = torch.autocast("cuda", torch.bfloat16, enabled=str(device).startswith("cuda"))

    def prepare(self, b, change=None, loose=None):
        """b: a batch as made by data.Demos. change: optional function that varies the pictures and
        the lens numbers K that belong to them (training only). loose: the same for the place of the fixed camera."""
        b = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
        pictures = torch.cat([b["scene"], b["wrist"]])
        if change is not None:
            pictures, K = change(pictures, torch.cat([b["scene_K"], b["wrist_K"]]))
            b["scene_K"], b["wrist_K"] = K.chunk(2)
        if loose is not None:
            b["scene_pos"], b["scene_rot"] = loose(b["scene_pos"], b["scene_rot"])
        cuts = {}                                                              # name -> first row and column, size
        if self.close or self.fine:
            wrist, corner = pictures.chunk(2)[1], b["look"].long()
            assert wrist.shape[-2:] == (240, 320)
        if self.close:
            cuts["close"] = corner, CLOSE
        if self.fine:
            cuts["fine"] = torch.tensor([FINE_AT[tuple(x)] for x in corner.tolist()], device=corner.device), FINE
        for name, (at, _) in cuts.items():
            b[name + "_K"] = b["wrist_K"].clone()
            b[name + "_K"][:, :2, 2] -= at.flip(-1)
            b[name + "_pos"], b[name + "_rot"] = b["wrist_pos"], b["wrist_rot"]
        cams = ["scene", "wrist", *cuts]
        with torch.no_grad(), self.amp:
            seen = list(self.eyes(pictures).float().chunk(2))
            seen += [self.eyes(cut_out(wrist, *cut)).float() for cut in cuts.values()]
        words, keep = self.reader(b["command"], self.policy.c.apart)
        if "ask" in b:                                                         # training: other words for the same pictures
            b["ask_for"] = (*self.reader(b["ask"], self.policy.c.apart), b["ask_points"])
        o = dict(zip(cams, seen), words=words, keep=keep, past=b["past"],
                 state=hand_state(b["hand_pos"], b["hand_rot"], b["grip"]))
        o["belt"] = b["belt"] if "belt" in b else torch.zeros_like(b["hand_pos"])
        for c in cams:
            size = cuts[c][1] if c in cuts else b[c].shape[-2:]
            o[c + "_ray"] = point_rays(b[c + "_K"], b[c + "_pos"], b[c + "_rot"], size)
        return o, b

    @torch.no_grad()
    def act(self, observations: list[dict], cameras: list[dict], over: bool = False):
        """observations: from HouseEnv; cameras: {"scene": camera_info, "wrist": camera_info} for each of them.
        over: see Policy.act."""
        b = {c: torch.from_numpy(np.stack([o[c] for o in observations])).permute(0, 3, 1, 2) for c in ("scene", "wrist")}
        b.update({k: torch.tensor(np.stack([o[k] for o in observations]), dtype=torch.float32)
                  for k in ("hand_pos", "hand_rot", "grip")})
        b["belt"] = torch.tensor(np.stack([o.get("belt", np.zeros(3)) for o in observations]), dtype=torch.float32)
        b["past"] = torch.tensor(np.stack([look_back(o["path"], len(o["path"]) - 1) for o in observations]), dtype=torch.float32)
        for c in ("scene", "wrist"):
            for k in ("K", "pos", "rot"):
                b[f"{c}_{k}"] = torch.tensor(np.stack([x[c][k] for x in cameras]), dtype=torch.float32)
        b["look"] = torch.tensor([x["wrist"].get("look", LOOK) for x in cameras])
        o, _ = self.prepare(dict(b, command=[o["command"] for o in observations]))
        with self.amp:
            r = self.policy.act(o, over)
        return tuple(None if x is None else x.float().cpu().numpy() for x in r)
