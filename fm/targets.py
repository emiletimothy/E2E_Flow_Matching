"""Target distributions supported (approximately) on [0,1]^d with controlled Lipschitz constants.

Each target exposes:
  sample(n, rng) -> np.ndarray of shape (n, d)
  name: str
  d: int

These are used as the data-generating distribution. Training samples are drawn from
sample(n_train) and a large held-out reference set is drawn from sample(n_eval) for
computing W2.
"""
from __future__ import annotations

import numpy as np


class Target:
    name: str = "base"
    d: int = 2

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class TruncatedGaussianMixture(Target):
    """Smooth, Lipschitz-ish mixture of K Gaussians, rejection-sampled to [0,1]^d."""

    def __init__(self, d: int, K: int = 4, sigma: float = 0.07, seed: int = 0):
        self.d = d
        self.K = K
        self.sigma = sigma
        rng = np.random.default_rng(seed)
        # Place modes roughly on a grid inside [0.2, 0.8]^d
        self.means = 0.2 + 0.6 * rng.random((K, d))
        self.weights = np.ones(K) / K
        self.name = f"gmm_K{K}_d{d}"

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((n, self.d))
        filled = 0
        while filled < n:
            m = (n - filled) * 2
            comps = rng.choice(self.K, size=m, p=self.weights)
            x = self.means[comps] + self.sigma * rng.standard_normal((m, self.d))
            mask = np.all((x >= 0) & (x <= 1), axis=1)
            x = x[mask]
            take = min(len(x), n - filled)
            out[filled:filled + take] = x[:take]
            filled += take
        return out


class CosineDensity(Target):
    """p(x) propto 1 + a * prod_i cos(2 pi k_i x_i) on [0,1]^d.

    Lipschitz constant grows linearly with max(|k_i|). Sampled via rejection.
    """

    def __init__(self, d: int, k: int = 1, amp: float = 0.5, seed: int = 0):
        assert 0.0 <= amp < 1.0
        self.d = d
        self.k = k
        self.amp = amp
        self.name = f"cos_k{k}_d{d}"
        self._rng_seed = seed

    def _density(self, x: np.ndarray) -> np.ndarray:
        return 1.0 + self.amp * np.prod(np.cos(2 * np.pi * self.k * x), axis=-1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        # Max density is 1 + amp
        out = np.empty((n, self.d))
        filled = 0
        M = 1.0 + self.amp
        while filled < n:
            m = (n - filled) * 3
            x = rng.random((m, self.d))
            p = self._density(x)
            u = rng.random(m) * M
            mask = u < p
            x = x[mask]
            take = min(len(x), n - filled)
            out[filled:filled + take] = x[:take]
            filled += take
        return out


class SingleBump(Target):
    """Single smooth bump centered at 0.5 — 'benign' target for tightness comparison."""

    def __init__(self, d: int, sigma: float = 0.12, seed: int = 0):
        self.d = d
        self.sigma = sigma
        self.name = f"bump_d{d}"

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((n, self.d))
        filled = 0
        while filled < n:
            m = (n - filled) * 2
            x = 0.5 + self.sigma * rng.standard_normal((m, self.d))
            mask = np.all((x >= 0) & (x <= 1), axis=1)
            x = x[mask]
            take = min(len(x), n - filled)
            out[filled:filled + take] = x[:take]
            filled += take
        return out


def make_target(name: str, d: int, **kwargs) -> Target:
    if name == "gmm":
        return TruncatedGaussianMixture(d=d, **kwargs)
    if name == "cos":
        return CosineDensity(d=d, **kwargs)
    if name == "bump":
        return SingleBump(d=d, **kwargs)
    raise ValueError(name)
