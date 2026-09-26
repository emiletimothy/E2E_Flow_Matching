"""Experiment 1: W2 error vs n training samples, at fixed d in {2, 3, 4, 5}.

Predicts slope d(log W2)/d(log n) approx -1/d.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval
from fm.metrics import mc_floor_w2
from fm.plotting import ensure_dir, plot_samples_2d, plot_scaling, fit_loglog_slope


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp1")
SAMPLE_DIR = os.path.join(OUT_DIR, "samples")


def main():
    ensure_dir(OUT_DIR)
    ensure_dir(SAMPLE_DIR)

    ds = [2, 3, 4]
    ns = [128, 256, 512, 1024, 2048, 4096]
    seeds = [0, 1, 2]

    results = {}  # d -> {n -> [w2 per seed]}
    floors = {}

    t0 = time.time()
    for d in ds:
        target = make_target("gmm", d=d, K=4)
        rng = np.random.default_rng(123)
        floors[d] = mc_floor_w2(target.sample, 4000, rng, max_points=3000)
        print(f"\n=== d={d}  MC floor W2 ~ {floors[d]:.4f} ===")
        results[d] = {}
        for n in ns:
            ws = []
            for seed in seeds:
                # Steps scale with n so each datapoint is seen ~enough times.
                steps = max(8000, 4 * n)
                cfg = TrainConfig(
                    steps=steps,
                    batch_size=min(256, n),
                    lr=2e-3,
                    hidden=128,
                    depth=4,
                )
                res = train_and_eval(
                    target, n_train=n, seed=seed, cfg=cfg,
                    n_eval=4000, n_steps_ode=200, ode_method="rk4",
                )
                ws.append(res.w2)
                # Save 2D scatter for the first seed/n combination, only d==2
                if d == 2 and seed == 0:
                    plot_samples_2d(
                        res.train_samples,
                        res.gen_samples,
                        title=f"d={d}, n_train={n}, W2={res.w2:.4f}",
                        out_path=os.path.join(SAMPLE_DIR, f"samples_d{d}_n{n}.png"),
                        true_samples=res.ref_samples,
                    )
            results[d][n] = ws
            print(f"  d={d}  n={n:5d}  W2 mean={np.mean(ws):.4f}  std={np.std(ws):.4f}  (elapsed {time.time()-t0:.0f}s)")

    # Save raw
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(
            {"ds": ds, "ns": ns, "seeds": seeds, "floors": floors,
             "w2": {str(d): {str(n): results[d][n] for n in ns} for d in ds}},
            f, indent=2,
        )

    # Plot: W2 vs n for each d, with theoretical n^{-1/d} reference
    ys_dict = {}
    ref = {}
    for d in ds:
        means = np.array([np.mean(results[d][n]) for n in ns])
        # Subtract MC floor in quadrature (W2-style) — but for plotting we just show raw
        ys_dict[f"d={d}"] = means
        # Theoretical reference normalized to the first point
        slope = -1.0 / d
        intercept = np.log(means[0]) - slope * np.log(ns[0])
        ref[f"n^(-1/{d}) ref"] = (slope, intercept)

    plot_scaling(
        xs=np.array(ns),
        ys_dict=ys_dict,
        xlabel="n (training samples)",
        ylabel="W2(generated, true)",
        title="Exp 1: W2 error vs n training samples (GMM target)",
        out_path=os.path.join(OUT_DIR, "scaling_n.png"),
        reference=ref,
        log=True,
    )

    # Fitted slopes vs 1/d
    fitted = {}
    for d in ds:
        means = np.array([np.mean(results[d][n]) for n in ns])
        slope, _ = fit_loglog_slope(np.array(ns, dtype=float), means)
        fitted[d] = slope
        print(f"  fitted slope at d={d}: {slope:.3f}  (theory: -1/{d} = {-1/d:.3f})")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ds_arr = np.array(ds, dtype=float)
    ax.plot(ds_arr, [-fitted[d] for d in ds], "o-", label="-(fitted slope)")
    ax.plot(ds_arr, 1.0 / ds_arr, "--", label="theory 1/d")
    ax.set_xlabel("d")
    ax.set_ylabel("|slope of log W2 vs log n|")
    ax.set_title("Exp 1: fitted exponent vs 1/d")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fitted_exponents.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "fitted_slopes.json"), "w") as f:
        json.dump({str(d): fitted[d] for d in ds}, f, indent=2)

    print(f"\nExp 1 done in {time.time() - t0:.0f}s. Output in {OUT_DIR}")


if __name__ == "__main__":
    main()
