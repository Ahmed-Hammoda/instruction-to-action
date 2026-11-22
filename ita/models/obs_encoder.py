"""Observation encoder shared by the diffusion policy and the regression baseline.

Tokens (each modality has its own linear projection to d_model):
    1 language token          from lang       (B, 512)
    T_o scene-image tokens    from img_scene  (B, T_o, 384)
    T_o wrist-image tokens    from img_wrist  (B, T_o, 384)
    T_o state tokens          from state      (B, T_o, 8)
Each token also gets a learned "type" embedding (which modality) and, for the T_o history tokens, a
learned "time" embedding (which history frame). The from-scratch Transformer Encoder then mixes them:
memory (B, 1 + 3*T_o, d_model).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ita.models.transformer import Encoder

LANG_DIM, IMG_DIM = 512, 384


class ObsEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float,
                 state_dim: int = 8, obs_history: int = 2):
        super().__init__()
        self.proj_lang = nn.Linear(LANG_DIM, d_model)
        self.proj_scene = nn.Linear(IMG_DIM, d_model)
        self.proj_wrist = nn.Linear(IMG_DIM, d_model)
        self.proj_state = nn.Linear(state_dim, d_model)
        self.type_emb = nn.Embedding(4, d_model)            # 0 lang, 1 scene, 2 wrist, 3 state
        self.time_emb = nn.Embedding(obs_history, d_model)  # history position of image/state tokens
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.obs_history = obs_history

    def forward(self, obs: dict) -> torch.Tensor:
        T = obs["img_scene"].shape[1]
        time = self.time_emb.weight[:T][None]                                  # (1, T, D)
        te = self.type_emb.weight
        tokens = torch.cat([
            (self.proj_lang(obs["lang"]) + te[0])[:, None],                    # (B, 1, D)
            self.proj_scene(obs["img_scene"]) + te[1] + time,                  # (B, T, D)
            self.proj_wrist(obs["img_wrist"]) + te[2] + time,
            self.proj_state(obs["state"]) + te[3] + time,
        ], dim=1)
        return self.encoder(tokens)                                            # (B, 1 + 3T, D)
