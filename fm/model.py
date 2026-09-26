"""Small MLP velocity field v_theta(x, t) for flow matching."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_time_embed(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    """t: (B,) in [0,1]. Returns (B, dim)."""
    device = t.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device).float() / max(half - 1, 1)
    )
    args = t[:, None] * freqs[None] * 2 * math.pi
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.cat([emb, torch.zeros(emb.shape[0], dim - emb.shape[-1], device=device)], dim=-1)
    return emb


class VelocityMLP(nn.Module):
    def __init__(self, d: int, hidden: int = 128, depth: int = 4, t_embed: int = 32):
        super().__init__()
        self.d = d
        self.t_embed = t_embed
        layers = []
        in_dim = d + t_embed
        for _ in range(depth):
            layers += [nn.Linear(in_dim, hidden), nn.SiLU()]
            in_dim = hidden
        layers += [nn.Linear(in_dim, d)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_time_embed(t, self.t_embed)
        h = torch.cat([x, emb], dim=-1)
        return self.net(h)
