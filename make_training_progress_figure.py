"""Plot d=2 generated vs true samples at training checkpoints
10, 100, 1000, 10000 (also 100000 as a well-converged reference).

Trains a single flow-matching model, snapshotting samples at each checkpoint.
"""
from __future__ import annotations

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch

from fm.targets import make_target
from fm.model import VelocityMLP
from fm.sample import sample as ode_sample
from fm.metrics import w2_distance


HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(HERE, "results", "exp7", "fig_samples_training_progress.png")
OUT_PDF = os.path.join(HERE, "results", "exp7", "fig_samples_training_progress.pdf")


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

    d = 2
    n = 2048
    seed = 0
    checkpoints = [10, 100, 1000, 10000]
    max_steps = max(checkpoints)

    target = make_target("gmm", d=d, K=4)
    rng = np.random.default_rng(seed + 500)
    data = target.sample(n, rng)
    ref = target.sample(3000, rng)

    torch.manual_seed(seed)
    model = VelocityMLP(d=d, hidden=128, depth=4, t_embed=32)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    data_t = torch.from_numpy(data).float()
    batch_size = 256

    snapshots = {}  # step -> (gen_samples, w2)
    t0 = time.time()
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, n, (batch_size,))
        x1 = data_t[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand(batch_size)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        target_v = x1 - x0
        pred = model(xt, t)
        loss = ((pred - target_v) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

        if step in checkpoints:
            model.eval()
            gen = ode_sample(model, 3000, n_steps=200, method="rk4",
                             seed=seed + 1000)
            w2 = w2_distance(gen, ref, max_points=3000, seed=seed)
            snapshots[step] = (gen, w2)
            print(f"  step={step:6d}  W2={w2:.4f}  ({time.time()-t0:.0f}s)")
            model.train()

    fig, axes = plt.subplots(1, len(checkpoints),
                             figsize=(3.4 * len(checkpoints), 3.6),
                             sharex=True, sharey=True)

    for ax, step in zip(axes, checkpoints):
        gen, w2 = snapshots[step]
        # True reference in background.
        ax.scatter(ref[:, 0], ref[:, 1], s=6, alpha=0.20,
                   color="#b0b0b0", label="true", rasterized=True)
        # Training samples.
        ax.scatter(data[:, 0], data[:, 1], s=10, alpha=0.45,
                   color="#d62728", marker="x", label="training",
                   rasterized=True)
        # Generated samples.
        ax.scatter(gen[:, 0], gen[:, 1], s=8, alpha=0.45,
                   color="#1f4e79", label="generated", rasterized=True)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{step} steps   $W_2 = {w2:.3f}$")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.set_xlabel("$x_1$")

    axes[0].set_ylabel("$x_2$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02), framealpha=0.9)
    fig.suptitle(rf"Flow-matching generated samples across training  "
                 rf"($d={d}$, $n={n}$)", y=1.10)
    fig.tight_layout()
    fig.savefig(OUT_PNG)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
