"""Plotting utilities."""
from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_samples_2d(
    train_samples: np.ndarray,
    gen_samples: np.ndarray,
    title: str,
    out_path: str,
    true_samples: np.ndarray | None = None,
):
    """Side-by-side scatter of training, generated, (optional) true samples in 2D."""
    n_panels = 3 if true_samples is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4))
    axes = np.atleast_1d(axes)
    axes[0].scatter(train_samples[:, 0], train_samples[:, 1], s=4, alpha=0.5, c="tab:blue")
    axes[0].set_title(f"training data (n={len(train_samples)})")
    axes[1].scatter(gen_samples[:, 0], gen_samples[:, 1], s=4, alpha=0.5, c="tab:orange")
    axes[1].set_title("generated samples")
    if true_samples is not None:
        axes[2].scatter(true_samples[:, 0], true_samples[:, 1], s=4, alpha=0.5, c="tab:green")
        axes[2].set_title("true distribution (held-out)")
    for ax in axes:
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_scaling(
    xs: np.ndarray,
    ys_dict: dict[str, np.ndarray],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: str,
    reference: dict[str, tuple[float, float]] | None = None,
    log: bool = True,
):
    """ys_dict: label -> array of same length as xs (mean across seeds)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, ys in ys_dict.items():
        ax.plot(xs, ys, marker="o", label=label)
    if reference:
        for label, (slope, intercept) in reference.items():
            yref = np.exp(intercept) * xs ** slope
            ax.plot(xs, yref, "--", alpha=0.7, label=label)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def fit_loglog_slope(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Fit log y = slope * log x + intercept; return (slope, intercept)."""
    lx = np.log(xs)
    ly = np.log(ys)
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, intercept = np.linalg.lstsq(A, ly, rcond=None)[0]
    return float(slope), float(intercept)
