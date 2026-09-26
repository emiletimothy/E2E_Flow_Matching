"""Experiment 7: three concrete effects, upscaled.

Q1  W2 decreases with n_train.
Q2  W2 increases with dimension d.
Q3  W2 vs training iterations exhibits diminishing returns (plateau).

Compared to exp1–5 we upscale: larger n range up to 16384, 4 seeds, converged
training (steps ~ 6n or fixed large cap), RK4 with 200 ODE steps.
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
from fm.metrics import w2_distance, mc_floor_w2
from fm.plotting import ensure_dir, fit_loglog_slope, plot_samples_2d


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp7")


# ---------------------------------------------------------------------------
# Q1: W2 vs n_train at fixed d
# ---------------------------------------------------------------------------

def q1_n_scaling():
    print("\n" + "=" * 70)
    print("Q1: W2 vs n_train  (d in {2, 3},  4 seeds)")
    print("=" * 70)
    ds = [2, 3]
    ns = [128, 256, 512, 1024, 2048, 4096, 8192]
    seeds = [0, 1, 2]

    results = {}  # d -> {n -> [w2 per seed]}
    empirical = {}  # d -> {n -> [w2(train_data, ref) per seed]}
    t0 = time.time()
    for d in ds:
        target = make_target("gmm", d=d, K=4)
        results[d] = {}
        empirical[d] = {}
        for n in ns:
            fm_w, emp_w = [], []
            for seed in seeds:
                # Long enough to reach the model's capacity floor.
                steps = min(20000, max(10000, 6 * n))
                cfg = TrainConfig(steps=steps, batch_size=min(256, n),
                                  lr=2e-3, hidden=128, depth=4)
                res = train_and_eval(
                    target, n_train=n, seed=seed, cfg=cfg,
                    n_eval=6000, n_steps_ode=200, w2_max_points=3000,
                )
                fm_w.append(res.w2)
                # Also record W2(training empirical, ref) as the pure-statistical baseline.
                emp_w.append(w2_distance(res.train_samples, res.ref_samples,
                                         max_points=3000, seed=seed))
                # Save 2D sample panels for d=2, first seed.
                if d == 2 and seed == 0:
                    plot_samples_2d(
                        res.train_samples, res.gen_samples,
                        title=f"Q1  d={d}  n={n}  W2={res.w2:.4f}",
                        out_path=os.path.join(OUT_DIR, "samples", f"q1_d{d}_n{n}.png"),
                        true_samples=res.ref_samples,
                    )
            results[d][n] = fm_w
            empirical[d][n] = emp_w
            print(f"  d={d}  n={n:6d}  FM W2 = {np.mean(fm_w):.4f} ± {np.std(fm_w):.4f}"
                  f"   emp W2 = {np.mean(emp_w):.4f}   ({time.time()-t0:.0f}s)")

    # Plot: log-log W2 vs n, one line per d, plus empirical baseline.
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {2: "tab:blue", 3: "tab:red"}
    for d in ds:
        fm_means = np.array([np.mean(results[d][n]) for n in ns])
        fm_stds = np.array([np.std(results[d][n]) for n in ns])
        emp_means = np.array([np.mean(empirical[d][n]) for n in ns])
        c = colors[d]
        ax.errorbar(ns, fm_means, yerr=fm_stds, fmt="o-", color=c,
                    label=f"flow matching, d={d}")
        ax.plot(ns, emp_means, "s--", color=c, alpha=0.55,
                label=f"empirical W2(data, true), d={d}")
        slope = -1.0 / d
        yref = fm_means[0] * (np.array(ns, dtype=float) / ns[0]) ** slope
        ax.plot(ns, yref, ":", color=c, alpha=0.5,
                label=f"theory n^(-1/{d})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n_train"); ax.set_ylabel("W2(generated, true)")
    ax.set_title("Q1: more training samples ⇒ lower W2 (larger d ⇒ slower rate)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "q1_n_scaling.png"), dpi=140)
    plt.close(fig)

    # Fitted slopes summary.
    fitted = {}
    for d in ds:
        fm_means = np.array([np.mean(results[d][n]) for n in ns])
        slope, _ = fit_loglog_slope(np.array(ns, dtype=float), fm_means)
        emp_means = np.array([np.mean(empirical[d][n]) for n in ns])
        emp_slope, _ = fit_loglog_slope(np.array(ns, dtype=float), emp_means)
        fitted[d] = {"fm_slope": slope, "emp_slope": emp_slope, "theory": -1.0 / d}
        print(f"  d={d}: fitted FM slope {slope:.3f},  empirical slope {emp_slope:.3f},  theory {-1/d:.3f}")

    return {"ns": ns, "ds": ds, "results": results, "empirical": empirical, "fitted": fitted}


# ---------------------------------------------------------------------------
# Q2: W2 vs d at fixed n
# ---------------------------------------------------------------------------

def q2_d_scaling():
    print("\n" + "=" * 70)
    print("Q2: W2 vs dimension d  (n=4096, 4 seeds)")
    print("=" * 70)
    n_fixed = 4096
    ds = [2, 3, 4, 5, 6, 7]
    seeds = [0, 1, 2]
    t0 = time.time()

    means, stds, raw = [], [], {}
    for d in ds:
        target = make_target("gmm", d=d, K=4)
        ws = []
        for seed in seeds:
            cfg = TrainConfig(steps=15000, batch_size=256,
                              lr=2e-3, hidden=128, depth=4)
            res = train_and_eval(
                target, n_train=n_fixed, seed=seed, cfg=cfg,
                n_eval=6000, n_steps_ode=200, w2_max_points=3000,
            )
            ws.append(res.w2)
        raw[d] = ws
        means.append(np.mean(ws)); stds.append(np.std(ws))
        print(f"  d={d}  W2 = {np.mean(ws):.4f} ± {np.std(ws):.4f}  ({time.time()-t0:.0f}s)")

    ds_arr = np.array(ds, dtype=float)
    means = np.array(means); stds = np.array(stds)
    pred = n_fixed ** (-1.0 / ds_arr)
    C = float(np.exp(np.mean(np.log(means) - np.log(pred))))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(ds_arr, means, yerr=stds, fmt="o-", color="tab:purple",
                capsize=3, label=f"observed W2 (n={n_fixed})")
    ax.plot(ds_arr, C * pred, "--", color="k", alpha=0.6,
            label=f"C · n^(-1/d)  fit,  C={C:.3f}")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("W2(generated, true)")
    ax.set_title(f"Q2: higher dimension ⇒ larger W2  (n={n_fixed})")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "q2_d_scaling.png"), dpi=140)
    plt.close(fig)
    return {"n": n_fixed, "ds": ds, "means": means.tolist(), "stds": stds.tolist(),
            "raw": {d: raw[d] for d in ds}, "C": C}


# ---------------------------------------------------------------------------
# Q3: W2 vs training iterations at fixed n, d (diminishing returns)
# ---------------------------------------------------------------------------

def q3_training_saturation():
    print("\n" + "=" * 70)
    print("Q3: W2 vs training steps  (d=2, n=2048, 3 seeds)")
    print("=" * 70)
    d = 2
    n = 2048
    target = make_target("gmm", d=d, K=4)
    steps_list = [200, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
    seeds = [0, 1, 2]
    t0 = time.time()

    all_w2 = {s: [] for s in steps_list}
    all_loss = {s: [] for s in steps_list}
    for seed in seeds:
        rng = np.random.default_rng(seed + 500)
        data = target.sample(n, rng)
        ref = target.sample(6000, rng)
        # Train once for the maximum step count, evaluating W2 at each checkpoint.
        # This is cheaper and gives a monotone-in-training-time curve.
        cfg = TrainConfig(steps=max(steps_list), batch_size=256, lr=2e-3,
                          hidden=128, depth=4, seed=seed)
        # Manual training loop with checkpoints.
        import torch
        from fm.model import VelocityMLP
        torch.manual_seed(seed)
        device = torch.device("cpu")
        data_t = torch.from_numpy(data).float()
        model = VelocityMLP(d=d, hidden=cfg.hidden, depth=cfg.depth,
                            t_embed=cfg.t_embed)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loss_window = []
        checkpoint_set = set(steps_list)
        for step in range(1, max(steps_list) + 1):
            idx = torch.randint(0, n, (cfg.batch_size,))
            x1 = data_t[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand(cfg.batch_size)
            xt = (1 - t)[:, None] * x0 + t[:, None] * x1
            target_v = x1 - x0
            pred = model(xt, t)
            loss = ((pred - target_v) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            loss_window.append(loss.item())
            if len(loss_window) > 100:
                loss_window.pop(0)
            if step in checkpoint_set:
                gen = ode_sample(model, 6000, n_steps=200,
                                 method="rk4", seed=seed + 1000)
                w2 = w2_distance(gen, ref, max_points=3000, seed=seed)
                all_w2[step].append(w2)
                all_loss[step].append(float(np.mean(loss_window)))
                print(f"  seed={seed}  step={step:6d}  loss={np.mean(loss_window):.4f}  "
                      f"W2={w2:.4f}  ({time.time()-t0:.0f}s)")

    steps_arr = np.array(steps_list, dtype=float)
    w2_means = np.array([np.mean(all_w2[s]) for s in steps_list])
    w2_stds = np.array([np.std(all_w2[s]) for s in steps_list])
    loss_means = np.array([np.mean(all_loss[s]) for s in steps_list])

    # Slope between consecutive points: diminishing returns visualization.
    log_s = np.log(steps_arr)
    log_w = np.log(w2_means)
    marginal_slope = np.diff(log_w) / np.diff(log_s)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    ax.errorbar(steps_list, w2_means, yerr=w2_stds, fmt="o-", color="tab:green", capsize=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training steps"); ax.set_ylabel("W2")
    ax.set_title("Q3a: W2 vs steps (log-log)")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ax.errorbar(steps_list, w2_means, yerr=w2_stds, fmt="o-", color="tab:green", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("training steps"); ax.set_ylabel("W2")
    ax.set_title("Q3b: W2 vs steps (linear y)")
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    midpoints = np.sqrt(steps_arr[:-1] * steps_arr[1:])
    ax.plot(midpoints, marginal_slope, "o-", color="tab:orange")
    ax.axhline(0, color="k", linestyle="--", alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("training steps (geom. midpoint)")
    ax.set_ylabel("marginal Δlog(W2)/Δlog(steps)")
    ax.set_title("Q3c: marginal returns (→0 = plateau)")
    ax.grid(alpha=0.3)

    fig.suptitle("Q3: more gradient descent → diminishing returns")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "q3_training_saturation.png"), dpi=140)
    plt.close(fig)

    # Combined loss + W2 plot.
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(steps_list, loss_means, "s-", color="tab:blue", label="FM training loss")
    ax1.set_xscale("log"); ax1.set_xlabel("training steps")
    ax1.set_ylabel("FM loss", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.errorbar(steps_list, w2_means, yerr=w2_stds, fmt="o-",
                 color="tab:green", label="W2(generated, true)")
    ax2.set_ylabel("W2", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")
    ax1.grid(alpha=0.3)
    ax1.set_title("Q3: loss vs W2 across training steps")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "q3_loss_vs_w2.png"), dpi=140)
    plt.close(fig)

    return {"d": d, "n": n, "steps": steps_list,
            "w2_mean": w2_means.tolist(), "w2_std": w2_stds.tolist(),
            "loss_mean": loss_means.tolist(),
            "marginal_slope": marginal_slope.tolist()}


def main():
    ensure_dir(OUT_DIR)
    ensure_dir(os.path.join(OUT_DIR, "samples"))
    t0 = time.time()

    q1 = q1_n_scaling()
    q2 = q2_d_scaling()
    q3 = q3_training_saturation()

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        # Convert nested numpy-ish keys to strings.
        def to_json(obj):
            if isinstance(obj, dict):
                return {str(k): to_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [to_json(x) for x in obj]
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            return obj
        json.dump({"q1": to_json(q1), "q2": to_json(q2), "q3": to_json(q3)}, f, indent=2)

    print(f"\nAll of Exp 7 done in {time.time()-t0:.0f}s.  Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
