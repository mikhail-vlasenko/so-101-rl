"""Explore empty-jaw recovery on uninterrupted lift episodes, validation seed only."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.metrics import report
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.sim.env import setup, LiftEnv


@pytest.mark.skipif("WRIST_CHECKPOINT" not in os.environ, reason="Set WRIST_CHECKPOINT for the grip sweep")
def test_recovery():
    path = Path(os.environ["WRIST_CHECKPOINT"])
    cfg = saved_config(path.parent)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    r = cfg.lift.recovery
    for z, load in [(.16, .075), (.16, .045), (.16, .12), (.145, .085)]:
        r.hold_height_m, r.hold_error_rad = z, load
        data = rollout(env, net, "live", False, lift="recovery")
        assert np.isfinite(data["obs"]).all()
        print(z, load, report(data, slice(None)), flush=True)


@pytest.mark.skipif("WRIST_RUN" not in os.environ, reason="Set WRIST_RUN to validate checkpoints")
def test_recovery_checkpoints():
    out = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(out)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    paths = sorted(out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
    if (out/"final.pt").exists():
        paths.append(out/"final.pt")
    if "WRIST_CHECKPOINTS" in os.environ:
        paths = [out/name for name in os.environ["WRIST_CHECKPOINTS"].split(",")]
    assert paths
    results = {}
    for path in paths:
        net.load_state_dict(torch.load(path, weights_only=True))
        data = rollout(env, net, "live", False, lift="recovery")
        assert np.isfinite(data["obs"]).all()
        assert (data["short"] <= data["success"]).all()
        assert (data["final"] <= data["success"]).all()
        row = report(data, slice(None))
        results[path.name] = row
        print(path.name, row, flush=True)
    (out/"recovery_validation.json").write_text(json.dumps(results, indent=2)+"\n")
