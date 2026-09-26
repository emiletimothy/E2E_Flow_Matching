"""Conditional flow matching training with a Gaussian base and linear interpolant.

x_t = (1 - t) * x0 + t * x1,  with x0 ~ N(0, I), x1 ~ data.
Target velocity: x1 - x0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .model import VelocityMLP


@dataclass
class TrainConfig:
    steps: int = 5000
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 0.0
    hidden: int = 128
    depth: int = 4
    t_embed: int = 32
    device: str = "cpu"
    log_every: int = 0  # 0 disables
    seed: int = 0


def train_flow_matching(
    data: np.ndarray,
    cfg: TrainConfig,
) -> tuple[VelocityMLP, list[float]]:
    """Train a velocity field on the given data array of shape (n, d).

    Returns (model, loss_history).
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    n, d = data.shape
    device = torch.device(cfg.device)
    data_t = torch.from_numpy(data).float().to(device)

    model = VelocityMLP(d=d, hidden=cfg.hidden, depth=cfg.depth, t_embed=cfg.t_embed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    losses: list[float] = []
    bs = min(cfg.batch_size, n)
    for step in range(cfg.steps):
        idx = torch.randint(0, n, (bs,), device=device)
        x1 = data_t[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand(bs, device=device)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        target = x1 - x0
        pred = model(xt, t)
        loss = ((pred - target) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if cfg.log_every and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            print(f"  step {step:5d} | loss {loss.item():.4f}")

    return model, losses
