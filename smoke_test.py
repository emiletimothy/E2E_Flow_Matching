"""Smoke test: train a tiny FM model on 2D GMM and check W2 is sane."""
import numpy as np
from fm.targets import make_target
from fm.train import train_flow_matching, TrainConfig
from fm.sample import sample
from fm.metrics import w2_distance, mc_floor_w2

rng = np.random.default_rng(0)
target = make_target("gmm", d=2, K=4)
data = target.sample(2000, rng)
ref = target.sample(2000, rng)

cfg = TrainConfig(steps=2000, batch_size=256, lr=2e-3, hidden=128, depth=4)
model, losses = train_flow_matching(data, cfg)
print(f"final loss {losses[-1]:.4f}")

gen = sample(model, 2000, n_steps=100, method="rk4", seed=1)
w2 = w2_distance(gen, ref, max_points=1500)
floor = mc_floor_w2(target.sample, 1500, rng)
print(f"W2(gen, ref) = {w2:.4f}   |  MC floor ~ {floor:.4f}")
