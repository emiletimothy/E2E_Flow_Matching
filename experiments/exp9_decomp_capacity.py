"""Exp 9: two ablations for the paper.

  (A) ODE-discretization sweep: fix a well-trained model, sweep step count
      K in {2..256} for both Euler and RK4. Expected: Euler ~ 1/K, RK4 saturates
      almost immediately.
  (B) Model-capacity sweep: fix n, d, ODE steps; sweep hidden width. Expected:
      W2 drops with width then plateaus (approximation-error floor).
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import torch

from fm.targets import make_target
from fm.train import TrainConfig, train_flow_matching
from fm.model import VelocityMLP
from fm.sample import sample as ode_sample
from fm.metrics import w2_distance
from fm.plotting import ensure_dir


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(HERE, "results", "exp9", "results.json")


def part_A_discretization():
    print("\n" + "=" * 70)
    print("A: discretization sweep (Euler vs RK4)")
    print("=" * 70)
    d = 2
    n = 8000
    Ks = [2, 4, 8, 16, 32, 64, 128, 256]
    seeds = [0, 1, 2, 3, 4]

    target = make_target("gmm", d=d, K=4)
    results = {"euler": {K: [] for K in Ks}, "rk4": {K: [] for K in Ks}}
    t0 = time.time()

    for seed in seeds:
        rng = np.random.default_rng(seed + 700)
        data = target.sample(n, rng)
        ref = target.sample(6000, rng)
        cfg = TrainConfig(steps=20000, batch_size=256, lr=2e-3,
                          hidden=128, depth=4, seed=seed)
        print(f"  seed={seed}: training ({time.time()-t0:.0f}s so far)")
        model, _ = train_flow_matching(data, cfg)

        for K in Ks:
            for method in ("euler", "rk4"):
                gen = ode_sample(model, 3000, n_steps=K, method=method,
                                 seed=seed + 1000)
                w2 = w2_distance(gen, ref, max_points=3000, seed=seed)
                results[method][K].append(float(w2))
        print(f"  seed={seed} done  ({time.time()-t0:.0f}s)")

    # Convert int keys to strings for JSON.
    return {"d": d, "n": n, "Ks": Ks, "seeds": seeds,
            "results": {m: {str(K): v for K, v in results[m].items()} for m in results}}


def part_B_capacity():
    print("\n" + "=" * 70)
    print("B: model-capacity sweep (hidden width)")
    print("=" * 70)
    d = 2
    n = 2048
    widths = [16, 32, 64, 128, 256, 512]
    seeds = [0, 1, 2, 3, 4]

    target = make_target("gmm", d=d, K=4)
    results = {w: [] for w in widths}
    t0 = time.time()

    for w in widths:
        for seed in seeds:
            cfg = TrainConfig(steps=15000, batch_size=256, lr=2e-3,
                              hidden=w, depth=4, seed=seed)
            rng = np.random.default_rng(seed + 900)
            data = target.sample(n, rng)
            ref = target.sample(6000, rng)
            model, _ = train_flow_matching(data, cfg)
            gen = ode_sample(model, 3000, n_steps=200, method="rk4",
                             seed=seed + 1000)
            w2 = w2_distance(gen, ref, max_points=3000, seed=seed)
            results[w].append(float(w2))
            print(f"  hidden={w:4d}  seed={seed}  W2={w2:.4f}  ({time.time()-t0:.0f}s)")

    return {"d": d, "n": n, "widths": widths, "seeds": seeds,
            "results": {str(w): results[w] for w in widths}}


def main():
    ensure_dir(os.path.dirname(OUT_JSON))
    out = {}
    out["A"] = part_A_discretization()
    _save(out)
    out["B"] = part_B_capacity()
    _save(out)
    print(f"\nDone. Wrote {OUT_JSON}")


def _save(out):
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
