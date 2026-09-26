"""Experiment 5: sanity controls.

(a) KDE baseline: estimate the density with a Gaussian KDE, sample from it, and
    measure W2 to the truth. Lipschitz-density KDE has the same n^{-1/(d+2)} type rate;
    flow matching should match (not dramatically beat) the Lipschitz minimax rate.
(b) Smoothness ablation: smoother target (single bump, effectively analytic) vs
    Lipschitz-only (cos at fixed k). The smoother target should converge faster
    than n^{-1/d}, demonstrating the bound is sensitive to smoothness.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval
from fm.metrics import w2_distance
from fm.plotting import ensure_dir, fit_loglog_slope


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp5")


def kde_sample(data: np.ndarray, n_out: int, seed: int) -> np.ndarray:
    """Fit Gaussian KDE with Silverman bandwidth scaled by per-dim std; clip to [0,1]^d."""
    n, d = data.shape
    sigma = float(np.mean(np.std(data, axis=0)))
    # Silverman's rule of thumb (multivariate version with shared bandwidth).
    h = (4.0 / (d + 2.0)) ** (1.0 / (d + 4.0)) * sigma * n ** (-1.0 / (d + 4.0))
    kde = KernelDensity(kernel="gaussian", bandwidth=h).fit(data)
    s = kde.sample(int(n_out * 1.3), random_state=seed)
    s = np.clip(s, 0.0, 1.0)  # project to the known support
    return s[:n_out]


def control_kde(d=2):
    target = make_target("gmm", d=d, K=4)
    ns = [256, 512, 1024, 2048, 4096]
    seeds = [0, 1, 2]
    fm_w2, kde_w2 = {}, {}
    for n in ns:
        ws_fm, ws_kde = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed + 100)
            data = target.sample(n, rng)
            ref = target.sample(1500, rng)

            # FM
            cfg = TrainConfig(steps=max(8000, 4 * n), batch_size=min(256, n), lr=2e-3, hidden=128, depth=4)
            res = train_and_eval(target, n_train=n, seed=seed, cfg=cfg, n_eval=4000, n_steps_ode=200)
            ws_fm.append(res.w2)

            # KDE
            gen_kde = kde_sample(data, 3000, seed)
            ws_kde.append(w2_distance(gen_kde, ref, max_points=3000))
        fm_w2[n] = ws_fm
        kde_w2[n] = ws_kde
        print(f"  n={n:5d}  FM W2={np.mean(ws_fm):.4f}  KDE W2={np.mean(ws_kde):.4f}")
    return ns, fm_w2, kde_w2, d


def control_smoothness():
    """Compare benign smooth target (bump) vs fixed-k cos (Lipschitz only)."""
    d = 2
    ns = [256, 512, 1024, 2048, 4096]
    targets = {
        "smooth_bump": make_target("bump", d=d, sigma=0.12),
        "lipschitz_cos": make_target("cos", d=d, k=2, amp=0.5),
    }
    out = {}
    for name, target in targets.items():
        ws_n = {}
        for n in ns:
            ws = []
            for seed in [0, 1]:
                cfg = TrainConfig(steps=max(8000, 4 * n), batch_size=min(256, n), lr=2e-3, hidden=128, depth=4)
                res = train_and_eval(target, n_train=n, seed=seed, cfg=cfg, n_eval=4000, n_steps_ode=200)
                ws.append(res.w2)
            ws_n[n] = ws
            print(f"  {name:14s}  n={n:5d}  W2={np.mean(ws):.4f}")
        out[name] = ws_n
    return ns, out, d


def main():
    ensure_dir(OUT_DIR)
    t0 = time.time()

    print("\n[Exp 5a] KDE baseline (d=2)")
    ns, fm_w2, kde_w2, d = control_kde(d=2)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    fm_means = np.array([np.mean(fm_w2[n]) for n in ns])
    kde_means = np.array([np.mean(kde_w2[n]) for n in ns])
    ax.plot(ns, fm_means, "o-", label="Flow matching")
    ax.plot(ns, kde_means, "s-", label="Gaussian KDE")
    yref = fm_means[0] * (np.array(ns, dtype=float) / ns[0]) ** (-1.0 / d)
    ax.plot(ns, yref, "--", alpha=0.6, label=f"n^(-1/{d}) reference")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n_train"); ax.set_ylabel("W2")
    ax.set_title("Exp 5a: FM vs KDE baseline")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "kde_baseline.png"), dpi=130); plt.close(fig)
    s_fm, _ = fit_loglog_slope(np.array(ns, dtype=float), fm_means)
    s_kde, _ = fit_loglog_slope(np.array(ns, dtype=float), kde_means)
    print(f"  fitted slopes: FM={s_fm:.3f}  KDE={s_kde:.3f}  (theory -1/{d}={-1/d:.3f})")

    print("\n[Exp 5b] Smoothness ablation")
    ns2, smooth_out, d2 = control_smoothness()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, ws_n in smooth_out.items():
        means = np.array([np.mean(ws_n[n]) for n in ns2])
        slope, _ = fit_loglog_slope(np.array(ns2, dtype=float), means)
        ax.plot(ns2, means, "o-", label=f"{name} (slope {slope:.2f})")
    yref = np.array([np.mean(smooth_out['lipschitz_cos'][ns2[0]])]) * (np.array(ns2, dtype=float) / ns2[0]) ** (-1.0 / d2)
    ax.plot(ns2, yref, "--", alpha=0.6, label=f"n^(-1/{d2}) reference")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n_train"); ax.set_ylabel("W2")
    ax.set_title("Exp 5b: smoother target converges faster")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "smoothness.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "kde": {"ns": ns, "fm": {str(n): fm_w2[n] for n in ns}, "kde": {str(n): kde_w2[n] for n in ns},
                    "slope_fm": s_fm, "slope_kde": s_kde},
            "smoothness": {name: {str(n): ws_n[n] for n in ns2} for name, ws_n in smooth_out.items()},
        }, f, indent=2)
    print(f"Exp 5 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
