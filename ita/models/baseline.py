"""Regression baseline: the same observation encoder and Transformer decoder as the diffusion policy,
but the action chunk is predicted directly in one forward pass and trained with an L1 loss
(the "ACT-style" deterministic baseline of the proposal, without ACT's CVAE).

    memory  = ObsEncoder(obs)                               (B, S, D)
    queries = H learned query vectors (one per future step)  (B, H, D)
    actions = Linear(Decoder(queries, memory))              (B, H, 7)   normalised to [-1, 1]

Comparing it with the diffusion policy isolates what the diffusion objective adds: both models see the
same inputs and have the same backbone, only the output head and the loss differ.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ita.models.obs_encoder import ObsEncoder
from ita.models.transformer import Decoder


class RegressionPolicy(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m, d = cfg["model"], cfg["data"]
        self.horizon, self.action_dim = d["action_horizon"], m["action_dim"]
        self.obs_encoder = ObsEncoder(m["d_model"], m["n_heads"], m["n_enc_layers"], m["d_ff"], m["dropout"],
                                      m["state_dim"], d["obs_history"], m.get("lang_tokens", False))
        self.queries = nn.Parameter(torch.randn(self.horizon, m["d_model"]) * 0.02)
        self.decoder = Decoder(m["n_dec_layers"], m["d_model"], m["n_heads"], m["d_ff"], m["dropout"])
        self.head = nn.Linear(m["d_model"], self.action_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        memory, key = self.obs_encoder.encode(obs)              # key: padding mask of word tokens, or None
        q = self.queries[None].expand(memory.shape[0], -1, -1)
        cross = None if key is None else key[:, None, :]       # (B, 1, S): every query ignores padding
        return self.head(self.decoder(q, memory, cross_mask=cross))           # (B, H, 7)

    def compute_loss(self, batch: dict) -> torch.Tensor:
        """Masked L1 over the valid (non-padded) future steps."""
        err = (self(batch["obs"]) - batch["actions"]).abs().mean(-1)            # (B, H)
        m = batch["action_mask"]
        return (err * m).sum() / m.sum()

    @torch.no_grad()
    def predict_action_chunk(self, obs: dict) -> torch.Tensor:
        return self(obs).clamp(-1, 1)
