"""Experiment 4: decompose total error into discretization vs statistical vs optimization.

Discretization-only: train with very large n, sweep ODE steps K. Expect Euler ~ 1/K, RK4 fast.
Statistical-only: large K, well-trained, sweep n.
Optimization-only: moderate n, sweep training steps and observe loss plateau.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from fm.targets import make_target
from fm.train import TrainConfig, train_flow_matching
from fm.runner import train_and_eval
from fm.sample import sample as ode_sample
from fm.metrics import w2_distance
from fm.plotting import ensure_dir


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp4")


def discretization_sweep(target, n_large=8000, train_steps=16000):
    """Train once with lots of data; vary integration steps."""
    rng = np.random.default_rng(7)
    data = target.sample(n_large, rng)
    ref = target.sample(1500, rng)
    cfg = TrainConfig(steps=train_steps, batch_size=512, lr=2e-3, hidden=128, depth=4)
    model, _ = train_flow_matching(data, cfg)

    results = {"euler": {}, "rk4": {}}
    Ks = [2, 4, 8, 16, 32, 64, 128, 256]
    for K in Ks:
        for method in ["euler", "rk4"]:
            gen = ode_sample(model, 3000, n_steps=K, method=method, seed=42)
            w2 = w2_distance(gen, ref, max_points=3000)
            results[method][K] = w2
            print(f"  discretization sweep: K={K:4d} {method:5s} W2={w2:.4f}")
    return results, Ks


def statistical_sweep(target, K=200, train_steps=None):
    ns = [256, 512, 1024, 2048, 4096]
    out = {}
    for n in ns:
        ws = []
        for seed in [0, 1]:
            steps = train_steps if train_steps else max(8000, 4 * n)
            cfg = TrainConfig(steps=steps, batch_size=min(256, n), lr=2e-3, hidden=128, depth=4)
            res = train_and_eval(target, n_train=n, seed=seed, cfg=cfg, n_eval=4000, n_steps_ode=K)
            ws.append(res.w2)
        out[n] = ws
        print(f"  statistical sweep: n={n:5d}  W2={np.mean(ws):.4f}")
    return out, ns


def optimization_sweep(target, n=1024):
    """Sweep training steps; check loss plateau and resulting W2."""
    rng = np.random.default_rng(11)
    data = target.sample(n, rng)
    ref = target.sample(1500, rng)
    steps_list = [500, 1000, 2000, 4000, 8000, 16000]
    out = {}
    for steps in steps_list:
        cfg = TrainConfig(steps=steps, batch_size=min(256, n), lr=2e-3, hidden=128, depth=4)
        model, losses = train_flow_matching(data, cfg)
        gen = ode_sample(model, 3000, n_steps=128, method="rk4", seed=0)
        w2 = w2_distance(gen, ref, max_points=3000)
        out[steps] = {"w2": w2, "final_loss": float(np.mean(losses[-100:]))}
        print(f"  optimization sweep: steps={steps:5d}  loss={out[steps]['final_loss']:.4f}  W2={w2:.4f}")
    return out, steps_list


def main():
    ensure_dir(OUT_DIR)
    t0 = time.time()
    target = make_target("gmm", d=2, K=4)

    print("\n[Exp 4a] Discretization sweep")
    disc, Ks = discretization_sweep(target)
    print(f"\n[Exp 4b] Statistical sweep (large K, train converged)")
    stat, ns = statistical_sweep(target)
    print(f"\n[Exp 4c] Optimization sweep")
    optim, steps_list = optimization_sweep(target)

    # Plot discretization
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(Ks, [disc["euler"][K] for K in Ks], "o-", label="Euler")
    ax.plot(Ks, [disc["rk4"][K] for K in Ks], "s-", label="RK4")
    # Reference 1/K line
    yref = np.array([disc["euler"][Ks[0]]]) * Ks[0] / np.array(Ks, dtype=float)
    ax.plot(Ks, yref, "--", alpha=0.6, label="1/K reference (Euler)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("# ODE steps K"); ax.set_ylabel("W2")
    ax.set_title("Exp 4a: discretization error")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "discretization.png"), dpi=130); plt.close(fig)

    # Plot statistical
    fig, ax = plt.subplots(figsize=(6, 4.5))
    means = np.array([np.mean(stat[n]) for n in ns])
    ax.plot(ns, means, "o-", label="W2 (well-trained, large K)")
    # Theory n^{-1/d} reference
    slope = -1/target.d
    yref = means[0] * (np.array(ns, dtype=float) / ns[0]) ** slope
    ax.plot(ns, yref, "--", label=f"n^(-1/{target.d}) reference")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n_train"); ax.set_ylabel("W2")
    ax.set_title("Exp 4b: statistical error (other sources minimized)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "statistical.png"), dpi=130); plt.close(fig)

    # Plot optimization
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    losses = [optim[s]["final_loss"] for s in steps_list]
    w2s = [optim[s]["w2"] for s in steps_list]
    ax[0].plot(steps_list, losses, "o-")
    ax[0].set_xscale("log"); ax[0].set_xlabel("training steps"); ax[0].set_ylabel("FM loss (last 100)")
    ax[0].set_title("Exp 4c: training loss plateau"); ax[0].grid(alpha=0.3)
    ax[1].plot(steps_list, w2s, "o-")
    ax[1].set_xscale("log"); ax[1].set_xlabel("training steps"); ax[1].set_ylabel("W2")
    ax[1].set_title("Exp 4c: W2 vs training steps"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "optimization.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "discretization": {m: {str(K): disc[m][K] for K in Ks} for m in disc},
            "statistical": {str(n): stat[n] for n in ns},
            "optimization": {str(s): optim[s] for s in steps_list},
        }, f, indent=2)
    print(f"Exp 4 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
