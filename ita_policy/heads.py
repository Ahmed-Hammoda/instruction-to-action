"""The last part of the policy: three ways to turn the decoder's output into a chunk of actions.

    regression   one answer                                             L1 error
    flow         start from noise and move it to a good chunk           error of the direction
    mixture      several answers with a score, the robot uses the best  L1 error of the answers, soft minimum

Every head gets `decode(tokens) -> features`, both (B, horizon, width). The actions are normalised.
"""
import torch
import torch.nn as nn

from ita_policy.blocks import waves


def miss(a, x, turn: bool):
    """How wrong the actions a are, per number. Absolute error, except for the three turning directions with turn=True.

    Only 1 of 40 examples needs a turn. The absolute error counts how often something is wrong, so "never turn" was the
    best answer and the hand never turned. The square counts how much is wrong, and a missed turn is a big mistake.
    """
    e = (a - x).abs()
    return torch.cat([e[..., :3], (e[..., 3:6] / 3) ** 2, e[..., 6:]], -1) if turn else e


def mean_valid(err, valid):
    """err (B, H), valid (B, H): mean over the steps that count."""
    return (err * valid).sum() / valid.sum().clamp(min=1)


class Regression(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.turn = c.turn
        self.queries = nn.Parameter(torch.randn(c.horizon, c.width) * 0.02)
        self.out = nn.Linear(c.width, c.actions)

    def sample(self, decode, n):
        return self.out(decode(self.queries.expand(n, -1, -1)))

    def loss(self, decode, x, valid):
        return mean_valid(miss(self.sample(decode, len(x)), x, self.turn).mean(-1), valid)


class Flow(nn.Module):
    """Straight path x_t = (1 - t) actions + t noise; the network predicts the direction noise - actions."""

    def __init__(self, c, steps: int = 10):
        super().__init__()
        self.steps, self.shape = steps, (c.horizon, c.actions)
        self.place = nn.Parameter(torch.randn(c.horizon, c.width) * 0.02)
        self.inp = nn.Linear(c.actions, c.width)
        self.time = nn.Sequential(nn.Linear(17, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.out = nn.Linear(c.width, c.actions)

    def direction(self, decode, x, t):
        return self.out(decode(self.inp(x) + self.place + self.time(waves(t[:, None], 8))[:, None]))

    def loss(self, decode, x, valid):
        noise, t = torch.randn_like(x), torch.rand(len(x), device=x.device)
        s = t[:, None, None]
        # steps that do not count are hidden, or the network could read the future push out of them
        noisy = torch.where(valid[..., None] > 0, (1 - s) * x + s * noise, noise)
        return mean_valid((self.direction(decode, noisy, t) - (noise - x)).pow(2).mean(-1), valid)

    def sample(self, decode, n):
        x = torch.randn(n, *self.shape, device=self.place.device)
        for i in range(self.steps):
            t = torch.full((n,), 1 - i / self.steps, device=x.device)
            x = x - self.direction(decode, x, t) / self.steps
        return x


class Mixture(nn.Module):
    def __init__(self, c, soft: float = 0.05):
        super().__init__()
        self.soft, self.modes, self.turn = soft, c.modes, c.turn
        self.queries = nn.Parameter(torch.randn(c.horizon, c.width) * 0.02)
        self.out = nn.Linear(c.width, c.modes * c.actions)
        self.score = nn.Linear(c.width, c.modes)

    def answers(self, decode, n):
        f = decode(self.queries.expand(n, -1, -1))
        return self.out(f).unflatten(-1, (self.modes, -1)), self.score(f.mean(1)).log_softmax(-1)

    def loss(self, decode, x, valid):
        a, score = self.answers(decode, len(x))                             # (B, H, K, A), (B, K)
        err = miss(a, x[:, :, None], self.turn).mean(-1)                    # (B, H, K)
        err = (err * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        return -self.soft * torch.logsumexp(score - err / self.soft, -1).mean()

    def sample(self, decode, n):
        a, score = self.answers(decode, n)
        return a[torch.arange(n, device=a.device), :, score.argmax(-1)]


HEADS = dict(regression=Regression, flow=Flow, mixture=Mixture)
