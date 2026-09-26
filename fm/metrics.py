"""W2 (and sliced-W2) estimation between empirical samples."""
from __future__ import annotations

import numpy as np
import ot


def w2_distance(x: np.ndarray, y: np.ndarray, max_points: int = 3000, seed: int = 0) -> float:
    """Exact 2-Wasserstein between two empirical samples (subsampled to max_points).

    Returns W_2 = sqrt(min_pi sum pi_ij ||x_i - y_j||^2 / n).
    """
    rng = np.random.default_rng(seed)
    if len(x) > max_points:
        x = x[rng.choice(len(x), max_points, replace=False)]
    if len(y) > max_points:
        y = y[rng.choice(len(y), max_points, replace=False)]
    a = np.ones(len(x)) / len(x)
    b = np.ones(len(y)) / len(y)
    M = ot.dist(x, y, metric="sqeuclidean")
    cost = ot.emd2(a, b, M, numItermax=200000)
    return float(np.sqrt(max(cost, 0.0)))


def sliced_w2(x: np.ndarray, y: np.ndarray, n_projections: int = 200, seed: int = 0) -> float:
    """Cheaper sliced 2-Wasserstein for higher d."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    projs = rng.standard_normal((n_projections, d))
    projs /= np.linalg.norm(projs, axis=1, keepdims=True) + 1e-12
    xp = x @ projs.T  # (n, P)
    yp = y @ projs.T
    xp_sorted = np.sort(xp, axis=0)
    yp_sorted = np.sort(yp, axis=0)
    # Match by quantile: if sizes differ, interpolate
    if xp_sorted.shape[0] != yp_sorted.shape[0]:
        n = min(xp_sorted.shape[0], yp_sorted.shape[0])
        idx_x = np.linspace(0, xp_sorted.shape[0] - 1, n).astype(int)
        idx_y = np.linspace(0, yp_sorted.shape[0] - 1, n).astype(int)
        xp_sorted = xp_sorted[idx_x]
        yp_sorted = yp_sorted[idx_y]
    sq = (xp_sorted - yp_sorted) ** 2
    return float(np.sqrt(sq.mean()))


def mc_floor_w2(sampler, n: int, rng: np.random.Generator, max_points: int = 3000) -> float:
    """Two independent samples of size n from the true distribution; their W2 is the MC floor."""
    a = sampler(n, rng)
    b = sampler(n, rng)
    return w2_distance(a, b, max_points=max_points)
