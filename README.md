# Verifying the $O(n^{-1/d})$ Error Bound for Flow Matching

We provide small-scale experiments for testing the worst-case bound

$$W_2(\hat\mu_n, \mu) = O(n^{-1/d})$$

for flow matching on Lipschitz densities supported on $[0,1]^d$. The bound bundles
**(i) gradient-training error**, **(ii) generalization from $n$ training samples**,
and **(iii) ODE-sampling discretization error**.

## Setup

- **Model**: small MLP `v_θ(x, t)` with sinusoidal time embedding (`fm/model.py`).
- **Loss**: conditional flow matching with Gaussian base and linear interpolant
  $x_t = (1-t)x_0 + t x_1$, target velocity $x_1 - x_0$ (`fm/train.py`).
- **Sampling**: Euler or RK4 (`fm/sample.py`).
- **Metric**: 2-Wasserstein $W_2$ via exact OT (`POT`, `fm/metrics.py`).
- **Targets**: truncated Gaussian mixtures, oscillatory cosine densities,
  smooth single bumps — all on $[0,1]^d$ (`fm/targets.py`).

## Install & run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh
```

Each experiment writes plots + raw JSON to `results/expN/`.

## Experiments

### Exp 1 — Scaling in $n$ at fixed $d$
File: `experiments/exp1_n_scaling.py`. For $d \in \{2,3,4\}$ and
$n \in \{128, 256, \ldots, 4096\}$, train, sample, measure $W_2$ to a held-out reference;
fit slope of $\log W_2$ vs $\log n$. Compare to theory $-1/d$. Also dumps 2D scatter
of training vs generated vs true samples for $d=2$.

### Exp 2 — Scaling in $d$ at fixed $n$
File: `experiments/exp2_d_scaling.py`. Fix $n=2048$, vary $d \in \{2,\ldots,6\}$;
compare $W_2$ to the predicted form $C \cdot n^{-1/d}$.

### Exp 3 — Tightness via adversarial Lipschitz target
File: `experiments/exp3_adversarial.py`. Compare a benign smooth bump against an
oscillatory $1 + \tfrac12\cos(2\pi k\cdot x)$ density with $k \sim n^{1/d}$, so
oscillation frequency is tuned to the *resolution* attainable at sample size $n$.
The adversarial target should track the worst-case $n^{-1/d}$ slope; the benign
target should beat it.

### Exp 4 — Error decomposition
File: `experiments/exp4_decomposition.py`. Three sub-sweeps:
- **4a Discretization**: train with $n=8000$ samples to near-convergence, vary
  ODE step count $K$; show Euler $\sim 1/K$, RK4 much faster.
- **4b Statistical**: large $K$, long training, sweep $n$; expect $n^{-1/d}$.
- **4c Optimization**: fixed $n$, sweep training steps; show loss plateau and
  resulting $W_2$.

### Exp 5 — Sanity controls
File: `experiments/exp5_controls.py`. Two pieces:
- **5a KDE baseline**: compare flow matching to Gaussian KDE on the same target.
- **5b Smoothness ablation**: a smoother target (Gaussian bump, effectively analytic)
  should beat the Lipschitz rate; a fixed-frequency cosine (only Lipschitz) should
  saturate it.

### Exp 6 — Empirical-measure baseline (bonus)
File: `experiments/exp6_empirical_baseline.py`. No training. Just $W_2$(empirical
of size $n$, large reference sample). This is the **pure statistical $n^{-1/d}$ term**
(Dudley / Fournier–Guillin) and serves as the noise floor any generator can hope
to attain.

## Interpreting the slopes

Expect the *qualitative* prediction to hold cleanly (slope magnitudes monotonically
decrease with $d$, adversarial targets converge slower, smooth targets converge
faster) and the *quantitative* slope to undershoot $-1/d$ for two reasons:

1. **MC floor of the reference sample**: $W_2(\hat\mu_n, \hat\nu_m)$ with finite $m$
   plateaus once $n^{-1/d}$ drops below $m^{-1/d}$.
2. **Pre-asymptotic regime**: the $n^{-1/d}$ rate is asymptotic; small-$n$ constants
   inflate the apparent fit slope toward zero.

These effects also distort the *pure* empirical baseline (Exp 6), giving an honest
upper-bound on the slope any FM model can recover in our regime.

## File map

```
fm/                       # library
  model.py                # MLP velocity field
  train.py                # CFM training loop
  sample.py               # Euler / RK4 ODE sampler
  targets.py              # Lipschitz targets on [0,1]^d
  metrics.py              # W2 (exact) and sliced-W2
  plotting.py             # log-log plots, sample scatters
  runner.py               # train+sample+W2 helper
experiments/
  exp1_n_scaling.py
  exp2_d_scaling.py
  exp3_adversarial.py
  exp4_decomposition.py
  exp5_controls.py
  exp6_empirical_baseline.py
results/                  # populated after running
diag.py                   # quick capacity/step diagnostic
smoke_test.py             # one-config sanity check
```
