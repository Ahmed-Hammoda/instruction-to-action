"""The policy we train ourselves.

What it gets (all of it is also known on a real robot):
    eyes      80 points for the fixed camera and 80 for the camera on the hand, from a ready-made vision encoder
    rays      for every point: where the camera is and in which direction the point lies, in the robot's own frame.
              The fixed camera stands somewhere else in every scene; this is how the model knows left from right.
    words     the command, one vector per word piece
    state     hand position, hand rotation, how closed the fingers are. No joint angles, so another arm can be used.
    memory    (option) where the hand was and how closed it was during the last 3 seconds. Without it the model cannot
              know if it is on the way down to an object or has just tried to take it.
    close     (option) 80 more points for the middle of the hand camera, twice as large. That camera sees very wide,
              so without this one point covers about 5 cm of the table when the hand is at the object.

What it gives:
    16 actions, about one second of hand movement
    where the wanted object and the destination are, in metres. Only used in training, to teach it to find objects.

    all tokens -> Transformer encoder -> memory -> Transformer decoder (16 action tokens) -> head
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from ita_policy.blocks import Stack, waves
from ita_policy.encoders import GRID, TEXT_WIDTH, VISION_WIDTH
from ita_policy.heads import HEADS, mean_valid


@dataclass
class PolicyConfig:
    width: int = 384
    heads: int = 6
    enc_layers: int = 5
    dec_layers: int = 5
    dropout: float = 0.1
    vision: tuple = ("dinov2",)          # one or more of encoders.VISION
    head: str = "regression"             # regression, flow or mixture
    modes: int = 5                       # answers of the mixture head
    horizon: int = 16
    actions: int = 7
    find_weight: float = 1.0             # importance of finding the objects (error in metres)
    memory: bool = False
    forget: float = 0.2                  # training: so often the memory is hidden, or the model would only copy itself
    close: bool = False


SIZES = {"20m": dict(width=384, heads=6, enc_layers=5, dec_layers=5),
         "100m": dict(width=768, heads=12, enc_layers=6, dec_layers=6)}
STATE = 10
BACK = (4, 8, 16, 24, 32, 48)            # the memory: so many steps of 66 ms ago


def point_rays(K, pos, rot, size=(240, 320)):
    """Camera (B, 3, 3), (B, 3), (B, 3, 3) -> (B, 80, 6): camera position and viewing direction of every point."""
    rows, cols = GRID
    v = (torch.arange(rows, device=K.device) + 0.5) * size[0] / rows
    u = (torch.arange(cols, device=K.device) + 0.5) * size[1] / cols
    v, u = torch.meshgrid(v.to(K), u.to(K), indexing="ij")
    f, cx, cy = K[:, 0, 0, None], K[:, 0, 2, None], K[:, 1, 2, None]
    u, v = u.flatten()[None], v.flatten()[None]
    d = torch.stack([(u - cx) / f, -(v - cy) / f, -torch.ones_like(u).expand(len(K), -1)], -1)   # looks along -z
    d = nn.functional.normalize(d, dim=-1) @ rot.transpose(1, 2)
    return torch.cat([pos[:, None].expand_as(d), d], -1)


def look_back(path, now, first=0):
    """The rows of the path at BACK steps before `now`. Before the first step the hand stood still."""
    return path[np.maximum(now - np.array(BACK), first)]


def hand_state(pos, rot, grip):
    """(B, 3), (B, 3, 3), (B,) -> (B, 10). Two columns of the rotation are enough and have no jumps."""
    return torch.cat([pos, rot[:, :, 0], rot[:, :, 1], grip[:, None]], -1)


def mlp(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))


class Policy(nn.Module):
    def __init__(self, c: PolicyConfig | None = None):
        super().__init__()
        self.c = c = c or PolicyConfig()
        D, see = c.width, VISION_WIDTH * len(c.vision)
        self.see = nn.Sequential(nn.LayerNorm(see), nn.Linear(see, D))
        self.read = nn.Sequential(nn.LayerNorm(TEXT_WIDTH), nn.Linear(TEXT_WIDTH, D))
        self.ray, self.state = mlp(6 * 13, D), mlp(STATE + 3 * 12, D)
        self.place = nn.Parameter(torch.randn(GRID[0] * GRID[1], D) * 0.02)
        self.kind = nn.Parameter(torch.randn(4, D) * 0.02)                    # fixed camera, hand camera, words, state
        self.finders = nn.Parameter(torch.randn(2, D) * 0.02)                 # wanted object, destination
        self.encoder = Stack(c.enc_layers, D, c.heads, c.dropout)
        self.decoder = Stack(c.dec_layers, D, c.heads, c.dropout, cross=True)
        self.find = nn.Linear(D, 3)
        self.head = HEADS[c.head](c)
        if c.memory:
            self.past, self.when = mlp(4 + 3 * 12, D), nn.Parameter(torch.randn(len(BACK), D) * 0.02)
        if c.close:
            self.kind_close = nn.Parameter(torch.randn(D) * 0.02)
        self.register_buffer("a_mean", torch.zeros(c.actions))
        self.register_buffer("a_std", torch.ones(c.actions))

    def encode(self, o):
        """o: scene, wrist (B, 80, F); scene_ray, wrist_ray (B, 80, 6); words (B, L, 768); keep (B, L); state (B, 10)
        with memory: past (B, 6, 4), hand position and fingers at BACK; with close: close, close_ray like wrist"""
        B = len(o["state"])
        parts = [self.see(o[c]) + self.ray(waves(o[c + "_ray"], 6)) + self.place + self.kind[i]
                 for i, c in enumerate(("scene", "wrist"))]
        s, hide = o["state"], None
        if self.c.close:
            parts.append(self.see(o["close"]) + self.ray(waves(o["close_ray"], 6)) + self.place + self.kind_close)
        if self.c.memory:
            way = o["past"][..., :3] - s[:, None, :3]                         # seen from where the hand is now
            hide = len(parts) * len(self.place)                               # where these tokens begin
            parts.append(self.past(torch.cat([way, o["past"][..., 3:], waves(way, 6)[..., 3:]], -1)) + self.when)
        parts += [(self.state(torch.cat([s, waves(s[:, :3], 6)[:, 3:]], -1)) + self.kind[3])[:, None],
                  self.finders.expand(B, -1, -1)]
        n = sum(p.shape[1] for p in parts)
        keep = torch.cat([torch.ones(B, n, dtype=torch.bool, device=s.device), o["keep"]], 1)
        if self.training and hide is not None:
            keep[:, hide:hide + len(BACK)] = torch.rand(B, 1, device=s.device) >= self.c.forget
        memory = self.encoder(torch.cat(parts + [self.read(o["words"]) + self.kind[2]], 1), keep=keep)
        return memory, keep, self.find(memory[:, n - 2:n])

    def losses(self, o, actions, valid, points):
        """actions (B, H, 7) in [-1, 1]; valid (B, H); points (B, 2, 3), nan when there is no destination."""
        memory, keep, found = self.encode(o)
        x = (actions - self.a_mean) / self.a_std
        act = self.head.loss(lambda t: self.decoder(t, memory, keep), x, valid.float())
        real = points.isfinite().all(-1)
        find = mean_valid((found - points.nan_to_num()).abs().mean(-1), real)
        return dict(loss=act + self.c.find_weight * find, act=act, find=find)

    @torch.no_grad()
    def act(self, o):
        """-> actions (B, H, 7) in [-1, 1] and the found points (B, 2, 3)."""
        memory, keep, found = self.encode(o)
        x = self.head.sample(lambda t: self.decoder(t, memory, keep), len(memory))
        return (x * self.a_std + self.a_mean).clamp(-1, 1), found

    # ------------------------------------------------------------ files
    def state_for_file(self):
        return dict(config=asdict(self.c), weights=self.state_dict())

    @classmethod
    def from_file(cls, path, device="cpu", key="policy"):
        f = torch.load(path, map_location=device, weights_only=True)[key]
        net = cls(PolicyConfig(**{**f["config"], "vision": tuple(f["config"]["vision"])}))
        net.load_state_dict(f["weights"])
        return net.to(device).eval()
