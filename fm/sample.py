"""ODE samplers (Euler, RK4) for the trained velocity field."""
from __future__ import annotations

import numpy as np
import torch

from .model import VelocityMLP


@torch.no_grad()
def sample(
    model: VelocityMLP,
    n: int,
    n_steps: int = 200,
    method: str = "rk4",
    device: str = "cpu",
    seed: int | None = None,
) -> np.ndarray:
    """Integrate dx/dt = v_theta(x, t) from t=0 to t=1, starting from N(0, I)."""
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(n, model.d, generator=gen, device=device)
    else:
        x = torch.randn(n, model.d, device=device)

    dt = 1.0 / n_steps
    model.eval()
    for k in range(n_steps):
        t0 = k * dt
        if method == "euler":
            tt = torch.full((n,), t0, device=device)
            x = x + dt * model(x, tt)
        elif method == "rk4":
            tt = torch.full((n,), t0, device=device)
            k1 = model(x, tt)
            k2 = model(x + 0.5 * dt * k1, tt + 0.5 * dt)
            k3 = model(x + 0.5 * dt * k2, tt + 0.5 * dt)
            k4 = model(x + dt * k3, tt + dt)
            x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(method)
    return x.cpu().numpy()
