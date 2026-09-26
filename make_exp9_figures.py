"""Paper-style figures for exp9: discretization sweep + hidden-width sweep."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib.pyplot as plt


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp9", "results.json")
OUT_DIR = os.path.join(HERE, "results", "exp9")


def _rcparams():
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def fig_discretization(data):
    A = data["A"]
    Ks = np.array(A["Ks"], dtype=float)
    n_seeds = len(A["seeds"])
    methods = [("euler", "Euler", "#c0392b", "o"),
               ("rk4",   "RK4",   "#1f4e79", "s")]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for method, label, color, marker in methods:
        arr = np.array([A["results"][method][str(int(K))] for K in Ks])
        med = np.median(arr, axis=1)
        lo = np.percentile(arr, 25, axis=1)
        hi = np.percentile(arr, 75, axis=1)
        ax.fill_between(Ks, lo, hi, color=color, alpha=0.18)
        ax.plot(Ks, med, marker=marker, linewidth=2, markersize=7,
                color=color, label=f"{label} (median)")

    # Reference slope 1/K for Euler.
    euler_med = np.array([np.median(A["results"]["euler"][str(int(K))]) for K in Ks])
    anchor_K, anchor_W = Ks[0], euler_med[0]
    yref = anchor_W * (anchor_K / Ks)
    ax.plot(Ks, yref, "--", color="#c0392b", alpha=0.5, linewidth=1.4,
            label=r"reference $\propto 1/K$")

    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"ODE steps $K$")
    ax.set_ylabel(r"$W_2(\hat p_n^{\mathrm{FM}}, \mu)$")
    ax.set_title(
        rf"ODE discretization: finer steps help Euler, RK4 saturates  "
        rf"($d={A['d']}$, $n={A['n']}$, {n_seeds} seeds)")
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(int(K)) for K in Ks])
    ax.grid(True, which="both", alpha=0.25, linestyle="-", linewidth=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_discretization.{ext}"))
    plt.close(fig)


def fig_capacity(data):
    B = data["B"]
    widths = np.array(B["widths"], dtype=float)
    n_seeds = len(B["seeds"])
    arr = np.array([B["results"][str(int(w))] for w in widths])  # [nw, seeds]
    med = np.median(arr, axis=1)
    lo = np.percentile(arr, 25, axis=1)
    hi = np.percentile(arr, 75, axis=1)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    color = "#0b6e2e"
    ax.fill_between(widths, lo, hi, color=color, alpha=0.18, label="IQR")
    ax.plot(widths, med, "o-", color=color, linewidth=2, markersize=7,
            label="median")

    # Individual seed dots, jittered.
    rng = np.random.default_rng(0)
    for i, w in enumerate(widths):
        ys = arr[i]
        xs = w * (1 + rng.uniform(-0.05, 0.05, size=len(ys)))
        ax.scatter(xs, ys, color=color, alpha=0.32, s=18, zorder=3)

    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("hidden width")
    ax.set_ylabel(r"$W_2(\hat p_n^{\mathrm{FM}}, \mu)$")
    ax.set_title(
        rf"Model capacity: $W_2$ drops then plateaus  "
        rf"($d={B['d']}$, $n={B['n']}$, {n_seeds} seeds)")
    ax.set_xticks(widths)
    ax.set_xticklabels([str(int(w)) for w in widths])
    ax.grid(True, which="both", alpha=0.25, linestyle="-", linewidth=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_capacity.{ext}"))
    plt.close(fig)


def main():
    _rcparams()
    with open(RESULTS) as f:
        data = json.load(f)
    fig_discretization(data)
    fig_capacity(data)
    print(f"wrote figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
