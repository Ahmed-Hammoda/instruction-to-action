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
    fine      (option) 80 more for the spot right in front of the finger tips, again twice as large: about 1 cm per point.

What it gives:
    16 actions, about one second of hand movement
    where the wanted object and the destination are, in metres. Only used in training, to teach it to find objects.
    with turn (option): how far the hand still has to turn before the fingers close or open. Also only for learning.
    with finish (option): how sure it is that the task is done.
    with aim (option): the exact place where the fingers close or open next, for example over one hole of a rack. The points
    above only say where the rack is. Only for learning.

In training it can also be asked for other objects in the same pictures (losses, ask). Then only the words change, so the
only way to answer is to connect words and objects.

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
    fine: bool = False                   # needs close
    turn: bool = False                   # learn to turn the hand: see heads.miss, and the angle that is still missing
    turn_weight: float = 0.5
    finish: bool = False                 # say when the task is done
    finish_weight: float = 0.1
    aim: bool = False                    # learn the place where the fingers move next: data.next_point
    aim_weight: float = 2.0
    ask_weight: float = 1.0              # like find_weight, for the other objects in the picture
    belt: bool = False                   # it is told how fast a belt runs, as a real line does
    apart: bool = False                  # wanted object, task and place come as separate, marked words: see encoders.Reader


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


def angle_numbers(turn):
    """(B,) radians -> (B, 2). Half a turn of the hand changes nothing for two fingers, so it gives the same numbers."""
    return torch.stack([torch.cos(2 * turn), torch.sin(2 * turn)], -1)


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
        if c.fine:
            self.kind_fine = nn.Parameter(torch.randn(D) * 0.02)
        if c.turn:
            self.turner, self.angle = nn.Parameter(torch.randn(1, D) * 0.02), nn.Linear(D, 2)
        if c.finish:
            self.ender, self.over = nn.Parameter(torch.randn(1, D) * 0.02), nn.Linear(D, 1)
        if c.aim:
            self.aimer, self.next = nn.Parameter(torch.randn(1, D) * 0.02), nn.Linear(D, 3)
        if c.belt:
            self.runs = mlp(3, D)
        if c.apart:
            self.roles = nn.Parameter(torch.randn(3, D) * 0.02)               # wanted object, what to do, place
        self.register_buffer("a_mean", torch.zeros(c.actions))
        self.register_buffer("a_std", torch.ones(c.actions))

    def encode(self, o):
        """with belt: belt (B, 3).
        o: scene, wrist (B, 80, F); scene_ray, wrist_ray (B, 80, 6); words (B, L, 768); keep (B, L); state (B, 10)
        with memory: past (B, 6, 4), hand position and fingers at BACK; with close: close, close_ray like wrist; the same for fine
        -> memory, keep, the two points found, with turn the missing angle as in `angle_numbers`, with finish how sure it is
        that the task is done (before the sigmoid), with aim the place where the fingers move next"""
        B = len(o["state"])
        parts = [self.see(o[c]) + self.ray(waves(o[c + "_ray"], 6)) + self.place + self.kind[i]
                 for i, c in enumerate(("scene", "wrist"))]
        s, hide = o["state"], None
        for name in ("close", "fine"):
            if getattr(self.c, name):
                parts.append(self.see(o[name]) + self.ray(waves(o[name + "_ray"], 6)) + self.place + getattr(self, "kind_" + name))
        if self.c.memory:
            way = o["past"][..., :3] - s[:, None, :3]                         # seen from where the hand is now
            hide = len(parts) * len(self.place)                               # where these tokens begin
            parts.append(self.past(torch.cat([way, o["past"][..., 3:], waves(way, 6)[..., 3:]], -1)) + self.when)
        now = self.state(torch.cat([s, waves(s[:, :3], 6)[:, 3:]], -1)) + self.kind[3]
        if self.c.belt:
            now = now + self.runs(10 * o["belt"])                             # metres per second in the robot's frame, about 0.1
        parts += [now[:, None],
                  self.finders.expand(B, -1, -1)]
        n = at = sum(p.shape[1] for p in parts)
        if self.c.turn:
            parts, n = parts + [self.turner.expand(B, -1, -1)], n + 1
        if self.c.finish:
            parts, n = parts + [self.ender.expand(B, -1, -1)], n + 1
        end = n - 1
        if self.c.aim:
            parts, n = parts + [self.aimer.expand(B, -1, -1)], n + 1
        keep = torch.cat([torch.ones(B, n, dtype=torch.bool, device=s.device), o["keep"]], 1)
        if self.training and hide is not None:
            keep[:, hide:hide + len(BACK)] = torch.rand(B, 1, device=s.device) >= self.c.forget
        words = self.read(o["words"][..., :TEXT_WIDTH]) + self.kind[2]
        if self.c.apart:
            words = words + o["words"][..., TEXT_WIDTH:] @ self.roles
        memory = self.encoder(torch.cat(parts + [words], 1), keep=keep)
        return (memory, keep, self.find(memory[:, at - 2:at]), self.angle(memory[:, at]) if self.c.turn else None,
                self.over(memory[:, end])[:, 0] if self.c.finish else None, s[:, :3] + self.next(memory[:, n - 1]) if self.c.aim else None)

    def losses(self, o, actions, valid, points, turn=None, finished=None, ask=None, aim=None):
        """actions (B, H, 7) in [-1, 1]; valid (B, H); points (B, 2, 3), nan when there is no destination;
        turn (B,): the angle that is still missing, in radians; finished (B,): 1 done, 0 not done, -1 unclear;
        aim (B, 3): where the fingers move next, nan when nobody knows;
        ask: other words, their keep, and the points they mean, for the same pictures"""
        memory, keep, found, angle, over, there = self.encode(o)
        x = (actions - self.a_mean) / self.a_std
        act = self.head.loss(lambda t: self.decoder(t, memory, keep), x, valid.float())
        real = points.isfinite().all(-1)
        find = mean_valid((found - points.nan_to_num()).abs().mean(-1), real)
        loss = dict(loss=act + self.c.find_weight * find, act=act, find=find)
        if self.c.turn:
            loss["angle"] = (angle - angle_numbers(turn)).pow(2).mean()
            loss["loss"] = loss["loss"] + self.c.turn_weight * loss["angle"]
        if self.c.finish and finished is not None:
            e = nn.functional.binary_cross_entropy_with_logits(over.float(), finished.clamp(min=0), reduction="none")
            loss["over"] = mean_valid(e, (finished >= 0).float())
            loss["loss"] = loss["loss"] + self.c.finish_weight * loss["over"]
        if self.c.aim and aim is not None:
            loss["aim"] = mean_valid((there - aim.nan_to_num()).abs().mean(-1), aim.isfinite().all(-1))
            loss["loss"] = loss["loss"] + self.c.aim_weight * loss["aim"]
        if ask is not None:
            words, keep, points = ask
            found = self.encode(dict(o, words=words, keep=keep))[2]
            loss["ask"] = mean_valid((found - points.nan_to_num()).abs().mean(-1), points.isfinite().all(-1))
            loss["loss"] = loss["loss"] + self.c.ask_weight * loss["ask"]
        return loss

    @torch.no_grad()
    def act(self, o, over: bool = False):
        """-> actions (B, H, 7) in [-1, 1] and the found points (B, 2, 3); with over also how sure it is that the task is
        done (B,), from 0 to 1, or None when it never learned that."""
        memory, keep, found, _, done, _ = self.encode(o)
        x = self.head.sample(lambda t: self.decoder(t, memory, keep), len(memory))
        r = (x * self.a_std + self.a_mean).clamp(-1, 1), found
        return (*r, None if done is None else done.float().sigmoid()) if over else r

    # ------------------------------------------------------------ files
    def state_for_file(self):
        return dict(config=asdict(self.c), weights=self.state_dict())

    @classmethod
    def from_file(cls, path, device="cpu", key="policy"):
        f = torch.load(path, map_location=device, weights_only=True)[key]
        net = cls(PolicyConfig(**{**f["config"], "vision": tuple(f["config"]["vision"])}))
        net.load_state_dict(f["weights"])
        return net.to(device).eval()
