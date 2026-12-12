"""Observation encoder shared by the diffusion policy and the regression baseline.

Tokens (each modality has its own linear projection to d_model):
    1 language token          from lang       (B, 512)
    T_o scene-image tokens    from img_scene  (B, T_o, 384)
    T_o wrist-image tokens    from img_wrist  (B, T_o, 384)
    T_o state tokens          from state      (B, T_o, 8)
Each token also gets a learned "type" embedding (which modality) and, for the T_o history tokens, a
learned "time" embedding (which history frame). The from-scratch Transformer Encoder then mixes them:
memory (B, 1 + 3*T_o, d_model).

Phase 5 option `lang_tokens=True` (model.lang_tokens in the config): the instruction is ALSO given word by word,
    L word tokens           from lang_tokens  (B, L, 512)   CLIP's last hidden state, one vector per word piece
                            with lang_mask    (B, L)        True = real word piece, False = padding
so small words ("between", "and close it") get their own token instead of being averaged into one vector.
Padding tokens are masked out of every attention (encoder self-attention and the decoder's cross-attention):
`encode` returns (memory, key_mask). Models trained without the option are unchanged (same parameters, same output).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ita.models.transformer import Encoder

LANG_DIM, IMG_DIM = 512, 384


class ObsEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float,
                 state_dim: int = 8, obs_history: int = 2, lang_tokens: bool = False):
        super().__init__()
        self.lang_tokens = lang_tokens
        if lang_tokens:
            self.proj_words = nn.Linear(LANG_DIM, d_model)
            self.word_type = nn.Parameter(torch.zeros(d_model))                # "this is a word token"
        self.proj_lang = nn.Linear(LANG_DIM, d_model)
        self.proj_scene = nn.Linear(IMG_DIM, d_model)
        self.proj_wrist = nn.Linear(IMG_DIM, d_model)
        self.proj_state = nn.Linear(state_dim, d_model)
        self.type_emb = nn.Embedding(4, d_model)            # 0 lang, 1 scene, 2 wrist, 3 state
        self.time_emb = nn.Embedding(obs_history, d_model)  # history position of image/state tokens
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.obs_history = obs_history

    def forward(self, obs: dict) -> torch.Tensor:
        memory, mask = self.encode(obs)
        assert mask is None, "word tokens need the key mask: call encode() and pass it to the decoder"
        return memory

    def encode(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
        """-> memory (B, S, D) and key_mask (B, S) bool (True = real token), or None without word tokens."""
        T = obs["img_scene"].shape[1]
        time = self.time_emb.weight[:T][None]                                  # (1, T, D)
        te = self.type_emb.weight
        parts = [(self.proj_lang(obs["lang"]) + te[0])[:, None]]             # (B, 1, D)
        if self.lang_tokens:
            parts.append(self.proj_words(obs["lang_tokens"]) + self.word_type)  # (B, L, D)
        tokens = torch.cat(parts + [
            self.proj_scene(obs["img_scene"]) + te[1] + time,                  # (B, T, D)
            self.proj_wrist(obs["img_wrist"]) + te[2] + time,
            self.proj_state(obs["state"]) + te[3] + time,
        ], dim=1)
        if not self.lang_tokens:
            return self.encoder(tokens), None                                  # (B, 1 + 3T, D)
        B, S = tokens.shape[:2]
        ones = torch.ones(B, 1, dtype=torch.bool, device=tokens.device)
        key = torch.cat([ones, obs["lang_mask"].bool(), ones.expand(B, 3 * T)], dim=1)   # (B, S)
        return self.encoder(tokens, key[:, None, :].expand(B, S, S)), key      # (B, 1 + L + 3T, D)
