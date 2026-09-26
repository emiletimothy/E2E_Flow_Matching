"""Plot generated vs true samples at d=3 for n in {128, 1024, 8192}.

Since d=3 samples can't be shown in a single 2D scatter, we show all three
pairwise projections (dim 0-1, 0-2, 1-2) as columns; rows are the different n.
"""
from __future__ import annotations

import os
import time
import numpy as np
import matplotlib.pyplot as plt

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval


HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(HERE, "results", "exp7", "fig_samples_d3.png")
OUT_PDF = os.path.join(HERE, "results", "exp7", "fig_samples_d3.pdf")


def train_and_sample_d3(n, seed=0):
    target = make_target("gmm", d=3, K=4)
    steps = min(20000, max(10000, 6 * n))
    cfg = TrainConfig(steps=steps, batch_size=min(256, n),
                      lr=2e-3, hidden=128, depth=4)
    res = train_and_eval(
        target, n_train=n, seed=seed, cfg=cfg,
        n_eval=3000, n_steps_ode=200, w2_max_points=3000,
    )
    return res


def main():
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    ns = [128, 1024, 8192]
    projections = [(0, 1), (0, 2), (1, 2)]

    t0 = time.time()
    runs = {}
    for n in ns:
        print(f"training d=3 n={n} ...")
        res = train_and_sample_d3(n)
        runs[n] = res
        print(f"  done in {time.time()-t0:.0f}s   W2={res.w2:.4f}")

    fig, axes = plt.subplots(len(ns), len(projections),
                             figsize=(10.5, 3.4 * len(ns)),
                             sharex=True, sharey=True)

    for r, n in enumerate(ns):
        res = runs[n]
        for c, (i, j) in enumerate(projections):
            ax = axes[r][c]
            # Reference "true" cloud in the background.
            ax.scatter(res.ref_samples[:, i], res.ref_samples[:, j],
                       s=5, alpha=0.18, color="#b0b0b0", label="true", rasterized=True)
            # Training samples.
            ax.scatter(res.train_samples[:, i], res.train_samples[:, j],
                       s=10, alpha=0.55, color="#d62728", marker="x",
                       label="training", rasterized=True)
            # Generated samples.
            ax.scatter(res.gen_samples[:, i], res.gen_samples[:, j],
                       s=8, alpha=0.45, color="#1f4e79", label="generated",
                       rasterized=True)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_aspect("equal", adjustable="box")
            if r == 0:
                ax.set_title(f"projection $(x_{{{i+1}}}, x_{{{j+1}}})$")
            if c == 0:
                ax.set_ylabel(f"$n={n}$\n$W_2 = {res.w2:.3f}$")
            ax.grid(True, alpha=0.25, linewidth=0.5)

    # Single shared legend at the top.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.005), framealpha=0.9)
    fig.suptitle(r"Generated vs true samples,  $d=3$  (three pairwise projections)",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_PNG)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
