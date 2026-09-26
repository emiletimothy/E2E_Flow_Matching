"""Experiment 2: at fixed n, vary d in {2..6} and check W2 grows like n^{-1/d}."""
from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval
from fm.plotting import ensure_dir


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp2")


def main():
    ensure_dir(OUT_DIR)

    n_fixed = 2048
    ds = [2, 3, 4, 5, 6]
    seeds = [0, 1, 2]

    means, stds = [], []
    raw = {}
    t0 = time.time()
    for d in ds:
        target = make_target("gmm", d=d, K=4)
        ws = []
        for seed in seeds:
            cfg = TrainConfig(steps=max(8000, 4 * n_fixed), batch_size=256, lr=2e-3, hidden=128, depth=4)
            res = train_and_eval(
                target, n_train=n_fixed, seed=seed, cfg=cfg,
                n_eval=4000, n_steps_ode=200,
            )
            ws.append(res.w2)
        raw[d] = ws
        means.append(np.mean(ws))
        stds.append(np.std(ws))
        print(f"  d={d}  W2={np.mean(ws):.4f} ± {np.std(ws):.4f}  ({time.time()-t0:.0f}s)")

    ds_arr = np.array(ds, dtype=float)
    means = np.array(means)
    stds = np.array(stds)

    # Theoretical prediction (up to constant): n^{-1/d}
    pred = n_fixed ** (-1.0 / ds_arr)
    # Fit a single multiplicative constant so theory and observation share a scale
    C = float(np.exp(np.mean(np.log(means) - np.log(pred))))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(ds_arr, means, yerr=stds, fmt="o-", label=f"observed W2 (n={n_fixed})")
    ax.plot(ds_arr, C * pred, "--", label=f"theory  C · n^(-1/d), C={C:.3f}")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("W2(generated, true)")
    ax.set_title(f"Exp 2: W2 vs d at fixed n={n_fixed}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "w2_vs_d.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({"n": n_fixed, "ds": ds, "w2": {str(d): raw[d] for d in ds}, "C": C}, f, indent=2)
    print(f"Exp 2 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
