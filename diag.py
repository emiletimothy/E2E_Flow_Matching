"""Diagnostic: at fixed n=2048, d=2, see how W2 evolves with training steps + model size."""
import time
import numpy as np
from fm.targets import make_target
from fm.train import TrainConfig, train_flow_matching
from fm.sample import sample
from fm.metrics import w2_distance, mc_floor_w2

rng = np.random.default_rng(0)
d = 2
target = make_target("gmm", d=d, K=4)
n = 2048
data = target.sample(n, rng)
ref = target.sample(1500, rng)
print(f"MC floor: {mc_floor_w2(target.sample, 1500, rng):.4f}")

for hidden, depth in [(128, 4), (256, 5), (384, 6)]:
    for steps in [3000, 8000, 15000]:
        t0 = time.time()
        cfg = TrainConfig(steps=steps, batch_size=256, lr=2e-3, hidden=hidden, depth=depth)
        model, losses = train_flow_matching(data, cfg)
        gen = sample(model, 1500, n_steps=200, method="rk4", seed=1)
        w2 = w2_distance(gen, ref, max_points=1500)
        print(f"  hidden={hidden} depth={depth} steps={steps:5d}  loss={np.mean(losses[-100:]):.4f}  W2={w2:.4f}  ({time.time()-t0:.1f}s)")
