"""Experiment 6 (bonus): pure empirical-measure W2 baseline.

For a sample of size n from the target, W2(empirical_n, true) is known to scale as
n^{-1/d} (Dudley / Fournier–Guillin) for Lipschitz densities on [0,1]^d.

This is the *statistical* term that flow matching aspires to attain. Comparing the
FM curve to this baseline shows how much of the total error is data-quantity-driven
vs model/training/discretization-driven.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from fm.targets import make_target
from fm.metrics import w2_distance
from fm.plotting import ensure_dir, fit_loglog_slope


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp6")


def main():
    ensure_dir(OUT_DIR)
    ds = [2, 3, 4, 5]
    ns = [128, 256, 512, 1024, 2048, 4096, 8192]
    seeds = list(range(5))

    t0 = time.time()
    results = {}
    fitted = {}
    for d in ds:
        target = make_target("gmm", d=d, K=4)
        ws_by_n = {}
        for n in ns:
            ws = []
            for seed in seeds:
                rng = np.random.default_rng(seed * 1000 + n + d)
                emp = target.sample(n, rng)
                # Large reference to approximate the true distribution.
                ref = target.sample(8000, rng)
                # Use min(n, 3000) emp points (so small n actually uses ALL of them);
                # ref is large so W2(emp_n, ref) ~ W2(emp_n, true).
                ws.append(w2_distance(emp, ref, max_points=3000, seed=seed))
            ws_by_n[n] = ws
            print(f"  d={d}  n={n:5d}  W2(emp, true) = {np.mean(ws):.4f}  ({time.time()-t0:.0f}s)")
        results[d] = ws_by_n
        means = np.array([np.mean(ws_by_n[n]) for n in ns])
        slope, _ = fit_loglog_slope(np.array(ns, dtype=float), means)
        fitted[d] = slope
        print(f"  >>> d={d}  fitted slope = {slope:.3f}  (theory: -1/{d} = {-1/d:.3f})")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for d in ds:
        means = np.array([np.mean(results[d][n]) for n in ns])
        ax.plot(ns, means, marker="o", label=f"d={d} (slope {fitted[d]:.2f})")
    # Theoretical references through the first point of each d-curve
    for d in ds:
        means = np.array([np.mean(results[d][n]) for n in ns])
        slope = -1.0 / d
        yref = means[0] * (np.array(ns, dtype=float) / ns[0]) ** slope
        ax.plot(ns, yref, "--", alpha=0.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n (sample size)"); ax.set_ylabel("W2(empirical, true)")
    ax.set_title("Exp 6: empirical-measure W2 baseline — pure statistical rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "empirical_w2.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ds_arr = np.array(ds, dtype=float)
    ax.plot(ds_arr, [-fitted[d] for d in ds], "o-", label="|fitted slope|")
    ax.plot(ds_arr, 1.0 / ds_arr, "--", label="theory 1/d")
    ax.set_xlabel("d"); ax.set_ylabel("|slope|")
    ax.set_title("Exp 6: empirical W2 exponent vs 1/d")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fitted_exponents.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "ds": ds, "ns": ns,
            "w2": {str(d): {str(n): results[d][n] for n in ns} for d in ds},
            "fitted_slopes": {str(d): fitted[d] for d in ds},
        }, f, indent=2)
    print(f"Exp 6 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
