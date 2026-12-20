"""Opt-in reset distribution and throughput audit on the training GPU."""
from time import perf_counter

import numpy as np
import torch

from src.policy.settings import config
from src.sim.env import setup, LiftEnv


def test_reset_throughput():
    cfg = config()
    setup(cfg.lift.seed)
    env = LiftEnv(cfg)
    samples, attempts = [], []
    torch.cuda.synchronize()
    begin = perf_counter()
    for _ in range(100):
        env.reset()
        attempts.append(env.workspace.attempts)
        pixels = env.workspace.visible_pixels(env)
        samples.append(torch.cat([env.xyz, env.ee, env.half*2,
                                  pixels[:, None]], 1))
    torch.cuda.synchronize()
    elapsed = perf_counter()-begin
    print("workspace ms per batch", elapsed*10)
    rows = torch.cat(samples).cpu().numpy()
    print("draws", len(rows), "rounds mean/max", np.mean(attempts), max(attempts))
    print("percentiles xyz, ee, side lengths, pixels", np.percentile(rows,[0,5,50,95,100],axis=0))
    print("xy gap mm", np.percentile(1000*np.linalg.norm(rows[:, :2]-rows[:, 3:5], axis=1),[5,50,95]))
    assert (rows[:, 9] >= cfg.lift.workspace.min_pixels).all()
    assert (rows[:, :2].std(0) > 0.05).all()
    assert (rows[:, 3:6].std(0) > 0.03).all()
