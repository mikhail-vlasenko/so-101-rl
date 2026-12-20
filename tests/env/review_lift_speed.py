"""Opt-in validation sweep of motor action gains at fixed camera and servo rates."""
import os
from pathlib import Path

import numpy as np
import torch

from src.evaluation.metrics import report
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.sim.env import setup, LiftEnv


class Scaled:
    def __init__(self, net, arm, roll, jaw):
        self.net = net
        self.scale = torch.tensor([arm]*4 + [roll, jaw], device="cuda")

    def episode(self):
        self.net = self.net.episode()
        return self

    def mean(self, rgb, state):
        return (self.net.mean(rgb, state)*self.scale).clamp(-1, 1)


def test_control_gains():
    path = Path(os.environ["WRIST_CHECKPOINT"])
    cfg = saved_config(path.parent)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    env.reset()
    net = policy(env).eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    for arm, roll, jaw in [(1, 1, 1), (.8, .8, .8), (.65, .65, .65),
                           (.8, .8, 1), (.9, .9, .75), (1, 1, .8),
                           (1, 1, 1.15), (1, .6, 1), (1, 1.4, 1), (1.1, 1.1, 1.1)]:
        data = rollout(env, Scaled(net, arm, roll, jaw), "live", False)
        assert np.isfinite(data["obs"]).all()
        scores = report(data, slice(None))
        print("gain", arm, roll, jaw, " ".join(
            f"{k}={scores[k]:.3f}" for k in ("success", "first", "pinch", "final", "slide_mm", "floor", "drop")
        ), flush=True)
