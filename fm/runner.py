"""High-level helper: train + sample + evaluate W2 in one call."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .train import TrainConfig, train_flow_matching
from .sample import sample as ode_sample
from .metrics import w2_distance


@dataclass
class RunResult:
    n_train: int
    d: int
    seed: int
    w2: float
    final_loss: float
    train_samples: np.ndarray
    gen_samples: np.ndarray
    ref_samples: np.ndarray


def train_and_eval(
    target,
    n_train: int,
    seed: int,
    cfg: TrainConfig,
    n_eval: int = 4000,
    n_steps_ode: int = 200,
    ode_method: str = "rk4",
    w2_max_points: int = 3000,
) -> RunResult:
    rng = np.random.default_rng(seed)
    data = target.sample(n_train, rng)
    ref = target.sample(n_eval, rng)

    cfg.seed = seed
    model, losses = train_flow_matching(data, cfg)
    gen = ode_sample(model, n_eval, n_steps=n_steps_ode, method=ode_method, seed=seed + 1000)
    w2 = w2_distance(gen, ref, max_points=w2_max_points, seed=seed)
    return RunResult(
        n_train=n_train,
        d=target.d,
        seed=seed,
        w2=w2,
        final_loss=float(np.mean(losses[-100:])),
        train_samples=data,
        gen_samples=gen,
        ref_samples=ref,
    )
