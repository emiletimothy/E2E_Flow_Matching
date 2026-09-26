"""Make a clean, standalone W2-vs-n figure from results/exp7/results.json."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib.pyplot as plt

from fm.plotting import fit_loglog_slope

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp7", "results.json")
OUT = os.path.join(HERE, "results", "exp7", "w2_vs_n_clean.png")

with open(RESULTS) as f:
    data = json.load(f)
q1 = data["q1"]

ns = np.array(q1["ns"], dtype=float)
ds = [int(d) for d in q1["ds"]]

fig, ax = plt.subplots(figsize=(7.5, 5.2))
colors = {2: "#1f77b4", 3: "#d62728"}
markers = {2: "o", 3: "s"}

for d in ds:
    seed_arr = np.array([[q1["results"][str(d)][str(int(n))][s]
                          for s in range(len(q1["results"][str(d)][str(int(n))]))]
                         for n in ns])  # shape [n, seeds]
    means = seed_arr.mean(axis=1)
    stds = seed_arr.std(axis=1)
    slope, intercept = fit_loglog_slope(ns, means)
    c = colors[d]
    ax.fill_between(ns, means - stds, means + stds, color=c, alpha=0.15)
    ax.plot(ns, means, marker=markers[d], linewidth=2, color=c, markersize=8,
            label=f"$d={d}$  (fitted slope {slope:+.2f})")

    # Empirical W2 baseline (dashed, same colour, faint)
    emp_arr = np.array([[q1["empirical"][str(d)][str(int(n))][s]
                         for s in range(len(q1["empirical"][str(d)][str(int(n))]))]
                        for n in ns])
    emp_means = emp_arr.mean(axis=1)
    emp_slope, _ = fit_loglog_slope(ns, emp_means)
    ax.plot(ns, emp_means, linestyle="--", color=c, alpha=0.55,
            label=f"empirical W2(train, true), $d={d}$  (slope {emp_slope:+.2f})")

    # Theory reference n^{-1/d}, anchored to first FM point.
    slope_th = -1.0 / d
    yref = means[0] * (ns / ns[0]) ** slope_th
    ax.plot(ns, yref, linestyle=":", color=c, alpha=0.55,
            label=f"theory $n^{{-1/{d}}}$")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("n (training samples)", fontsize=12)
ax.set_ylabel(r"$W_2$(generated, true)", fontsize=12)
ax.set_title("Flow matching: $W_2$ decreases with training-set size $n$", fontsize=13)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
ax.set_xticks(ns)
ax.set_xticklabels([str(int(n)) for n in ns])

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"wrote {OUT}")
