"""Screen transfer candidates on a separate training seed before PPO.

Set DRAWER_PARENT to a global-spread lift GRU run and DRAWER_WEIGHTS to
comma-separated checkpoints. The normal sampler supplies the action noise.
The diagnostic never selects on the held-out drawer evaluation set.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from src.policy.model import policy
from src.policy.settings import config
from src.sim.env import LiftEnv, setup
from src.training.ppo import PPO


@pytest.mark.skipif("DRAWER_PARENT" not in os.environ, reason="requires global GRU run")
def test_transfer_candidates():
    folder = Path(os.environ["DRAWER_PARENT"])
    cfg = config(["recipe=drawer", "lift.seed=825721", "lift.worlds=128",
                  "lift.ppo.adaptive_spread=false", "lift.ppo.init_spread_multiplier=1.7"])
    w = cfg.lift
    setup(w.seed)
    env = LiftEnv(cfg)
    net = policy(env)
    learner = PPO(net, w.ppo)
    assert w.eval_seed != w.seed
    ref = None
    for name in os.environ["DRAWER_WEIGHTS"].split(","):
        net.initialize(torch.load(folder/name, weights_only=True),
                       spread_multiplier=w.ppo.init_spread_multiplier)
        setup(w.seed)
        batch, metrics = learner.collect(env)
        frames = batch["rgb"][:w.worlds].clone()
        if ref is None:
            ref = frames
        torch.testing.assert_close(frames, ref, rtol=0, atol=0)
        row = dict(name=name, std=float(net.logstd.exp().mean().detach()), worlds=w.worlds,
                   touch=int(env.drawer.touched.sum()), opened=int(env.drawer.opened.sum()),
                   grasp=round(metrics["grasp"].item()*w.worlds), lift=int(env.success.sum()))
        print("PARENT", json.dumps(row), flush=True)
        del batch
