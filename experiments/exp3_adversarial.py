"""Experiment 3: tightness. Compare a benign target (single Gaussian bump) to
an adversarial oscillatory Lipschitz target whose oscillation frequency scales with n^{1/d}.

The adversarial target should track the worst-case slope ~ n^{-1/d}; the benign one
should converge faster (the bound is not tight there).
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from fm.targets import make_target
from fm.train import TrainConfig
from fm.runner import train_and_eval
from fm.plotting import ensure_dir, plot_samples_2d, plot_scaling, fit_loglog_slope


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "exp3")
SAMPLE_DIR = os.path.join(OUT_DIR, "samples")


def main():
    ensure_dir(OUT_DIR)
    ensure_dir(SAMPLE_DIR)

    d = 2
    ns = [256, 512, 1024, 2048, 4096]
    seeds = [0, 1, 2]
    t0 = time.time()

    results = {"bump": {}, "cos_adv": {}}

    for n in ns:
        # Adversarial frequency k ~ n^{1/d}: high frequency at large n.
        k_adv = max(1, int(round(n ** (1.0 / d) / 4)))  # scaled down so amp stays controllable
        targets = {
            "bump": make_target("bump", d=d, sigma=0.12),
            "cos_adv": make_target("cos", d=d, k=k_adv, amp=0.5),
        }
        for name, target in targets.items():
            ws = []
            for seed in seeds:
                cfg = TrainConfig(steps=max(8000, 4 * n), batch_size=min(256, n), lr=2e-3, hidden=128, depth=4)
                res = train_and_eval(target, n_train=n, seed=seed, cfg=cfg, n_eval=4000, n_steps_ode=200)
                ws.append(res.w2)
                if seed == 0:
                    plot_samples_2d(
                        res.train_samples,
                        res.gen_samples,
                        title=f"{name} (n={n}, k={getattr(target,'k','—')}) W2={res.w2:.4f}",
                        out_path=os.path.join(SAMPLE_DIR, f"{name}_n{n}.png"),
                        true_samples=res.ref_samples,
                    )
            results[name][n] = ws
            print(f"  n={n:5d} {name:8s}  W2 mean={np.mean(ws):.4f}  ({time.time()-t0:.0f}s)")

    means_bump = np.array([np.mean(results["bump"][n]) for n in ns])
    means_adv = np.array([np.mean(results["cos_adv"][n]) for n in ns])
    ns_arr = np.array(ns, dtype=float)

    s_bump, _ = fit_loglog_slope(ns_arr, means_bump)
    s_adv, _ = fit_loglog_slope(ns_arr, means_adv)
    print(f"  fitted slope (benign bump): {s_bump:.3f}")
    print(f"  fitted slope (adversarial cos): {s_adv:.3f}  (theory: -1/{d} = {-1/d:.3f})")

    intercept_ref = np.log(means_adv[0]) - (-1.0/d) * np.log(ns_arr[0])
    plot_scaling(
        xs=ns_arr,
        ys_dict={"benign (bump)": means_bump, "adversarial (cos, k~n^(1/d))": means_adv},
        xlabel="n (training samples)",
        ylabel="W2(generated, true)",
        title=f"Exp 3: tightness — benign vs adversarial (d={d})",
        out_path=os.path.join(OUT_DIR, "tightness.png"),
        reference={f"n^(-1/{d}) ref": (-1.0/d, intercept_ref)},
        log=True,
    )

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "d": d, "ns": ns,
            "w2": {k: {str(n): v for n, v in r.items()} for k, r in results.items()},
            "slope_bump": s_bump, "slope_adv": s_adv,
        }, f, indent=2)

    print(f"Exp 3 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
