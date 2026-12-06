"""The full language-conditioned diffusion policy.

It has the same backbone as the regression baseline (ita/models/baseline.py): the shared ObsEncoder turns
the instruction, both camera histories and the robot state into a memory, and a Transformer Decoder reads
that memory. The difference is what the decoder is asked to do:

    baseline:   16 learned queries            -> the action chunk itself          (L1 loss)
    diffusion:  a NOISY action chunk + step k  -> the noise that was added to it   (MSE loss)

Encoder (run ONCE per observation, see ObsEncoder):
    1 language token + T_o scene + T_o wrist + T_o state tokens  -> memory (B, 1 + 3*T_o, D)

Decoder (run once per denoising step):
    noisy chunk x_k (B, H, 7) -> Linear -> (B, H, D) + positional encoding + timestep embedding of k
    memory' = [timestep token ; memory]                                       (B, 2 + 3*T_o, D)
    Decoder(x, memory') -> Linear(D, 7) -> predicted noise eps (B, H, 7)

    The step k is given twice: added to every action token (so each token knows how noisy it is) and as an
    extra memory token (so cross-attention can also use it). The timestep token is added AFTER the encoder,
    so the observation memory does not depend on k and is reused for all DDIM steps.

Training (compute_loss):
    k ~ Uniform{0..K-1}, noise ~ N(0, I), x_k = scheduler.add_noise(actions, noise, k)
    loss = MSE(model(obs, x_k, k), noise), averaged over the valid (non-padded) future steps only

Inference (predict_action_chunk):
    x_{K-1} ~ N(0, I) -> DDIM (10 steps by default) -> clean normalised chunk in [-1, 1]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ita.models.obs_encoder import ObsEncoder
from ita.models.transformer import Decoder, SinusoidalPositionalEncoding, SinusoidalTimestepEmbedding


class DiffusionPolicy(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m, d = cfg["model"], cfg["data"]
        self.horizon, self.action_dim = d["action_horizon"], m["action_dim"]
        D = m["d_model"]
        self.obs_encoder = ObsEncoder(D, m["n_heads"], m["n_enc_layers"], m["d_ff"], m["dropout"],
                                      m["state_dim"], d["obs_history"])
        self.action_proj = nn.Linear(self.action_dim, D)
        self.pos_enc = SinusoidalPositionalEncoding(D, max_len=self.horizon)
        self.time_emb = SinusoidalTimestepEmbedding(D)
        self.decoder = Decoder(m["n_dec_layers"], D, m["n_heads"], m["d_ff"], m["dropout"])
        self.head = nn.Linear(D, self.action_dim)

    def encode(self, obs: dict) -> torch.Tensor:
        """obs dict (see ita/data/dataset.py) -> memory (B, S, d_model)."""
        return self.obs_encoder(obs)

    def denoise(self, memory: torch.Tensor, noisy_actions: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the noise from an already encoded memory. noisy_actions (B, H, 7), t (B,) -> (B, H, 7)."""
        temb = self.time_emb(t)                                                # (B, D)
        x = self.pos_enc(self.action_proj(noisy_actions)) + temb[:, None]      # (B, H, D)
        mem = torch.cat([temb[:, None], memory], dim=1)                        # (B, 1 + S, D)
        return self.head(self.decoder(x, mem))                                 # (B, H, 7)

    def forward(self, obs: dict, noisy_actions: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the noise: (B, H, 7)."""
        return self.denoise(self.encode(obs), noisy_actions, t)

    def compute_loss(self, batch: dict, scheduler) -> torch.Tensor:
        """Masked epsilon-prediction MSE (the DDPM training objective)."""
        x0 = batch["actions"]                                                  # (B, H, 7) in [-1, 1]
        B = x0.shape[0]
        noise = torch.randn_like(x0)
        t = torch.randint(0, scheduler.num_train_steps, (B,), device=x0.device)
        x_t = scheduler.add_noise(x0, noise, t)
        err = (self(batch["obs"], x_t, t) - noise).pow(2).mean(-1)              # (B, H)
        m = batch["action_mask"]
        return (err * m).sum() / m.sum()

    @torch.no_grad()
    def predict_action_chunk(self, obs: dict, scheduler, num_inference_steps: int = 10,
                             generator: torch.Generator | None = None, noise_scale: float = 1.0) -> torch.Tensor:
        """Start from pure noise and run DDIM -> normalised actions (B, H, 7). Encode obs ONCE, reuse memory."""
        memory = self.encode(obs)
        shape = (memory.shape[0], self.horizon, self.action_dim)
        x0 = scheduler.sample(lambda x, t: self.denoise(memory, x, t), shape, num_inference_steps,
                              device=memory.device, generator=generator, noise_scale=noise_scale)
        return x0.clamp(-1, 1)


class FlowMatchingPolicy(DiffusionPolicy):
    """The same network as DiffusionPolicy, trained with flow matching (ita/diffusion/flow.py).

    `denoise(memory, x_t, t)` now predicts the VELOCITY v = noise - x0 instead of the noise. Only the loss and the
    sampler change, so diffusion vs flow matching is a clean comparison of the two objectives.
    """

    def compute_loss(self, batch: dict, flow) -> torch.Tensor:
        """Masked velocity MSE (the flow-matching objective)."""
        x0 = batch["actions"]                                                  # (B, H, 7) in [-1, 1]
        noise = torch.randn_like(x0)
        t = flow.sample_time(x0.shape[0], x0.device)                           # (B,) in [0, 1]
        x_t = flow.interpolate(x0, noise, t)
        err = (self(batch["obs"], x_t, flow.model_time(t)) - flow.target(x0, noise)).pow(2).mean(-1)   # (B, H)
        m = batch["action_mask"]
        return (err * m).sum() / m.sum()

    @torch.no_grad()
    def predict_action_chunk(self, obs: dict, flow, num_inference_steps: int = 10,
                             generator: torch.Generator | None = None, noise_scale: float = 1.0) -> torch.Tensor:
        """Start from pure noise and integrate the velocity to t = 0 -> normalised actions (B, H, 7)."""
        memory = self.encode(obs)
        shape = (memory.shape[0], self.horizon, self.action_dim)
        x0 = flow.sample(lambda x, t: self.denoise(memory, x, flow.model_time(t)), shape, num_inference_steps,
                         device=memory.device, generator=generator)
        return x0.clamp(-1, 1)
