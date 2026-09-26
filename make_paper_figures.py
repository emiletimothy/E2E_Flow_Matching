"""Paper-quality figures from results/exp7/results.json.

Produces:
  - fig_w2_vs_n.pdf/png : two-panel W2 vs n (d=2, d=3), median + IQR band,
                          empirical baseline as reference dashed line.
  - fig_w2_vs_d.pdf/png : W2 vs d at fixed n, error bars = 1 std.
  - fig_training_saturation.pdf/png : W2 vs training steps, median + IQR.

No theoretical n^{-1/d} lines. Slope annotations show fitted slope on each panel.
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp7", "results.json")
OUT_DIR = os.path.join(HERE, "results", "exp7")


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


def _fit_slope(x, y):
    lx, ly = np.log(x), np.log(y)
    m, b = np.polyfit(lx, ly, 1)
    # bootstrap 95% CI on slope
    n = len(x)
    slopes = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        try:
            s, _ = np.polyfit(lx[idx], ly[idx], 1)
            slopes.append(s)
        except np.linalg.LinAlgError:
            pass
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return m, lo, hi


def fig_w2_vs_n(data):
    q1 = data["q1"]
    ns = np.array([int(x) for x in q1["ns"]])
    ds = [int(x) for x in q1["ds"]]

    fig, axes = plt.subplots(1, len(ds), figsize=(9.5, 4.2), sharey=False)
    if len(ds) == 1:
        axes = [axes]

    for ax, d in zip(axes, ds):
        d_key = str(d)
        # Per-n array of seed results, then compute median + IQR.
        fm_arr = [np.asarray(q1["results"][d_key][str(int(n))], dtype=float) for n in ns]
        emp_arr = [np.asarray(q1["empirical"][d_key][str(int(n))], dtype=float) for n in ns]
        fm_med = np.array([np.median(x) for x in fm_arr])
        fm_lo = np.array([np.percentile(x, 25) for x in fm_arr])
        fm_hi = np.array([np.percentile(x, 75) for x in fm_arr])
        emp_med = np.array([np.median(x) for x in emp_arr])

        color_fm = "#1f4e79"
        color_emp = "#7a7a7a"

        ax.fill_between(ns, fm_lo, fm_hi, color=color_fm, alpha=0.20,
                        label="flow matching (IQR)")
        ax.plot(ns, fm_med, "o-", color=color_fm, linewidth=2, markersize=6,
                label="flow matching (median)")
        ax.plot(ns, emp_med, "s--", color=color_emp, linewidth=1.5, markersize=5,
                markerfacecolor="white", label=r"$W_2(\hat\mu_n, \mu)$ baseline")

        slope, lo, hi = _fit_slope(ns.astype(float), fm_med)
        n_seeds = len(fm_arr[0])
        ax.text(
            0.03, 0.05,
            f"$d={d}$   ({n_seeds} seeds)\n"
            f"fitted slope: ${slope:+.2f}$\n"
            rf"95% CI: $[{lo:+.2f},\, {hi:+.2f}]$",
            transform=ax.transAxes, fontsize=10,
            verticalalignment="bottom",
            bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.4"),
        )

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$n$ (training samples)")
        ax.set_ylabel(r"$W_2(\hat p_n^{\mathrm{FM}}, \mu)$")
        ax.set_title(f"dimension $d={d}$")
        ax.grid(True, which="both", alpha=0.25, linestyle="-", linewidth=0.5)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(int(n)) for n in ns], rotation=0)

    axes[-1].legend(loc="upper right", framealpha=0.9, borderpad=0.6)
    fig.suptitle("Wasserstein error decreases with training-set size",
                 y=1.02, fontsize=13)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_w2_vs_n.{ext}"))
    plt.close(fig)


def fig_w2_vs_d(data):
    q2 = data["q2"]
    ds = np.array([int(x) for x in q2["ds"]])
    raw = {int(d): np.asarray(q2["raw"][str(int(d))], dtype=float) for d in ds}
    means = np.array([raw[int(d)].mean() for d in ds])
    stds = np.array([raw[int(d)].std(ddof=1) for d in ds])
    n_fixed = int(q2["n"])
    n_seeds = len(next(iter(raw.values())))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    color = "#7d3c98"
    ax.errorbar(ds, means, yerr=stds, fmt="o-", color=color, linewidth=2,
                markersize=8, capsize=4, capthick=1.2, elinewidth=1.2,
                label=f"flow matching  ($n={n_fixed}$, {n_seeds} seeds)")
    # Individual seed markers, jittered.
    rng = np.random.default_rng(0)
    for d in ds:
        ys = raw[int(d)]
        xs = d + rng.uniform(-0.08, 0.08, size=len(ys))
        ax.scatter(xs, ys, color=color, alpha=0.35, s=18, zorder=3)

    ax.set_xlabel(r"dimension $d$")
    ax.set_ylabel(r"$W_2(\hat p_n^{\mathrm{FM}}, \mu)$")
    ax.set_title("Wasserstein error grows with dimension")
    ax.set_xticks(ds)
    ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.5)
    ax.legend(loc="upper left", framealpha=0.9, borderpad=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_w2_vs_d.{ext}"))
    plt.close(fig)


def fig_training_saturation(data):
    q3 = data["q3"]
    steps = np.array([int(x) for x in q3["steps"]])
    # Prefer per-seed data if extend has run; else fall back to mean/std.
    if "per_seed" in q3:
        w2 = [np.asarray(q3["per_seed"][str(int(s))], dtype=float) for s in steps]
        w2_med = np.array([np.median(x) for x in w2])
        w2_lo = np.array([np.percentile(x, 25) for x in w2])
        w2_hi = np.array([np.percentile(x, 75) for x in w2])
        n_seeds = len(w2[0])
    else:
        m = np.array(q3["w2_mean"], dtype=float)
        s = np.array(q3["w2_std"], dtype=float)
        w2_med = m; w2_lo = m - s; w2_hi = m + s
        n_seeds = 3

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    color = "#0b6e2e"
    ax.fill_between(steps, w2_lo, w2_hi, color=color, alpha=0.20,
                    label="IQR" if "per_seed" in q3 else r"$\pm 1$ std")
    ax.plot(steps, w2_med, "o-", color=color, linewidth=2, markersize=6,
            label="median" if "per_seed" in q3 else "mean")

    # Annotate a "knee" heuristically: first step where log-derivative gets shallow.
    lx = np.log(steps.astype(float))
    ly = np.log(w2_med)
    dslope = np.diff(ly) / np.diff(lx)
    knee_idx = None
    for i, s in enumerate(dslope):
        if s > -0.05:
            knee_idx = i
            break
    if knee_idx is not None:
        knee = steps[knee_idx]
        ax.axvline(knee, color="0.4", linestyle=":", linewidth=1)
        ax.text(knee * 1.15, w2_med.max() * 0.9, f"knee ≈ {knee}",
                fontsize=10, color="0.3")

    ax.set_xscale("log")
    ax.set_xlabel("training steps")
    ax.set_ylabel(r"$W_2(\hat p_n^{\mathrm{FM}}, \mu)$")
    ax.set_title(
        rf"Diminishing returns from more gradient descent  "
        rf"($d={int(q3['d'])}$, $n={int(q3['n'])}$, {n_seeds} seeds)")
    ax.grid(True, which="both", alpha=0.25, linestyle="-", linewidth=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_training_saturation.{ext}"))
    plt.close(fig)


def main():
    _rcparams()
    with open(RESULTS) as f:
        data = json.load(f)
    fig_w2_vs_n(data)
    fig_w2_vs_d(data)
    fig_training_saturation(data)
    print(f"wrote figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
