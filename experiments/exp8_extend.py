"""Extend exp7 results to more seeds. Reuses existing seeds from
results/exp7/results.json; only runs the *new* seeds and merges.

Targets: Q1 -> 8 seeds total, Q2 -> 6 seeds total, Q3 -> 6 seeds total.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval
from fm.sample import sample as ode_sample
from fm.metrics import w2_distance
from fm.plotting import ensure_dir


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(HERE, "results", "exp7", "results.json")

TARGET_SEEDS = {"q1": 8, "q2": 6, "q3": 6}


def _load_existing():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def extend_q1(data):
    q1 = data["q1"]
    ns = [int(x) for x in q1["ns"]]
    ds = [int(x) for x in q1["ds"]]
    target_seeds = TARGET_SEEDS["q1"]
    print("\n" + "=" * 70)
    print(f"Q1 extension: to {target_seeds} seeds")
    print("=" * 70)
    t0 = time.time()
    for d in ds:
        d_key = str(d)
        target = make_target("gmm", d=d, K=4)
        for n in ns:
            n_key = str(n)
            existing_fm = list(q1["results"][d_key][n_key])
            existing_emp = list(q1["empirical"][d_key][n_key])
            k_have = len(existing_fm)
            for seed in range(k_have, target_seeds):
                steps = min(20000, max(10000, 6 * n))
                cfg = TrainConfig(steps=steps, batch_size=min(256, n),
                                  lr=2e-3, hidden=128, depth=4)
                res = train_and_eval(
                    target, n_train=n, seed=seed, cfg=cfg,
                    n_eval=6000, n_steps_ode=200, w2_max_points=3000,
                )
                existing_fm.append(float(res.w2))
                existing_emp.append(
                    float(w2_distance(res.train_samples, res.ref_samples,
                                      max_points=3000, seed=seed)))
                print(f"  d={d}  n={n:6d}  seed={seed}  FM W2={res.w2:.4f}  "
                      f"({time.time()-t0:.0f}s)")
                # Persist after every run so partial progress is not lost.
                q1["results"][d_key][n_key] = existing_fm
                q1["empirical"][d_key][n_key] = existing_emp
                _save(data)


def extend_q2(data):
    q2 = data["q2"]
    ds = [int(x) for x in q2["ds"]]
    target_seeds = TARGET_SEEDS["q2"]
    print("\n" + "=" * 70)
    print(f"Q2 extension: to {target_seeds} seeds")
    print("=" * 70)
    n_fixed = int(q2["n"])
    t0 = time.time()
    for d in ds:
        d_key = str(d)
        target = make_target("gmm", d=d, K=4)
        raw = list(q2["raw"][d_key])
        k_have = len(raw)
        for seed in range(k_have, target_seeds):
            cfg = TrainConfig(steps=15000, batch_size=256,
                              lr=2e-3, hidden=128, depth=4)
            res = train_and_eval(
                target, n_train=n_fixed, seed=seed, cfg=cfg,
                n_eval=6000, n_steps_ode=200, w2_max_points=3000,
            )
            raw.append(float(res.w2))
            print(f"  d={d}  seed={seed}  W2={res.w2:.4f}  ({time.time()-t0:.0f}s)")
            q2["raw"][d_key] = raw
            _save(data)
    # Recompute means/stds/C.
    means, stds = [], []
    for d in ds:
        ws = q2["raw"][str(d)]
        means.append(float(np.mean(ws)))
        stds.append(float(np.std(ws)))
    q2["means"] = means
    q2["stds"] = stds
    ds_arr = np.array(ds, dtype=float)
    means_arr = np.array(means)
    pred = n_fixed ** (-1.0 / ds_arr)
    C = float(np.exp(np.mean(np.log(means_arr) - np.log(pred))))
    q2["C"] = C
    _save(data)


def extend_q3(data):
    """Q3 requires re-running the checkpointed training loop for new seeds."""
    q3 = data["q3"]
    steps_list = [int(x) for x in q3["steps"]]
    target_seeds = TARGET_SEEDS["q3"]
    # We only have per-step means from the previous run, not per-seed. Store a
    # new per-seed record and merge with the old means using inverse-variance
    # weighting later. Alternative: just rerun all seeds. Simpler.
    d = int(q3["d"]); n = int(q3["n"])
    per_seed = q3.setdefault("per_seed", {})  # step -> list of w2 per seed
    per_seed_loss = q3.setdefault("per_seed_loss", {})
    target = make_target("gmm", d=d, K=4)
    print("\n" + "=" * 70)
    print(f"Q3 extension: to {target_seeds} seeds (fresh, per-seed)")
    print("=" * 70)
    t0 = time.time()

    # Count how many seeds already recorded per-step.
    k_have = min([len(per_seed.get(str(s), [])) for s in steps_list], default=0)
    print(f"  per_seed store has {k_have} seeds; running seeds {k_have}..{target_seeds-1}")
    import torch
    from fm.model import VelocityMLP

    for seed in range(k_have, target_seeds):
        rng = np.random.default_rng(seed + 500)
        data_np = target.sample(n, rng)
        ref = target.sample(6000, rng)
        cfg = TrainConfig(steps=max(steps_list), batch_size=256, lr=2e-3,
                          hidden=128, depth=4, seed=seed)
        torch.manual_seed(seed)
        data_t = torch.from_numpy(data_np).float()
        model = VelocityMLP(d=d, hidden=cfg.hidden, depth=cfg.depth,
                            t_embed=cfg.t_embed)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loss_window = []
        checkpoints = set(steps_list)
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
            if step in checkpoints:
                gen = ode_sample(model, 6000, n_steps=200, method="rk4",
                                 seed=seed + 1000)
                w2 = w2_distance(gen, ref, max_points=3000, seed=seed)
                per_seed.setdefault(str(step), []).append(float(w2))
                per_seed_loss.setdefault(str(step), []).append(float(np.mean(loss_window)))
                print(f"  seed={seed}  step={step:6d}  loss={np.mean(loss_window):.4f}  "
                      f"W2={w2:.4f}  ({time.time()-t0:.0f}s)")
                _save(data)


def _save(data):
    with open(RESULTS_PATH, "w") as f:
        json.dump(data, f, indent=2)


def main():
    ensure_dir(os.path.dirname(RESULTS_PATH))
    data = _load_existing()
    extend_q3(data)  # cheapest — do first for early plot iteration
    extend_q2(data)
    extend_q1(data)  # most expensive — last
    print("\nDone.")


if __name__ == "__main__":
    main()
