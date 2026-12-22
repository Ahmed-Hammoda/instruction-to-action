"""Transformer blocks (pre-norm). Same design as version 1, with PyTorch's fast attention."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        assert width % heads == 0
        self.heads, self.dropout = heads, dropout
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)

    def forward(self, x, memory, keep=None):
        """keep: (B, S) True for memory tokens that may be read, None for all."""
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(B, memory.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        mask = None if keep is None else keep[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, mask, self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    """Self-attention, then (decoder only) reading the memory, then a small network per token."""

    def __init__(self, width: int, heads: int, dropout: float, cross: bool):
        super().__init__()
        self.n1, self.self_att = nn.LayerNorm(width), Attention(width, heads, dropout)
        self.cross = Attention(width, heads, dropout) if cross else None
        self.n2 = nn.LayerNorm(width) if cross else None
        self.n3 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory=None, keep=None):
        h = self.n1(x)
        x = x + self.drop(self.self_att(h, h, None if self.cross else keep))
        if self.cross:
            x = x + self.drop(self.cross(self.n2(x), memory, keep))
        return x + self.drop(self.ff(self.n3(x)))


class Stack(nn.Module):
    def __init__(self, layers: int, width: int, heads: int, dropout: float, cross: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(width, heads, dropout, cross) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        for b in self.blocks:                                # start close to "do nothing", so deep stacks train well
            for last in [b.self_att.out, b.ff[-1]] + ([b.cross.out] if cross else []):
                nn.init.normal_(last.weight, std=0.02 / math.sqrt(2 * layers))
                nn.init.zeros_(last.bias)

    def forward(self, x, memory=None, keep=None):
        for b in self.blocks:
            x = b(x, memory, keep)
        return self.norm(x)


def waves(x, n: int):
    """Sine and cosine of x at n frequencies, so that small differences in position are easy to see."""
    f = x[..., None] * (math.pi * 2.0 ** torch.arange(n, device=x.device, dtype=x.dtype))
    return torch.cat([x, f.sin().flatten(-2), f.cos().flatten(-2)], -1)
