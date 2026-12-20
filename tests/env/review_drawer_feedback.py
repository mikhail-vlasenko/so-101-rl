"""Opt-in drawer diagnostics. Set DRAWER_RUN to a completed local GRU run.

Use a separate seed and the reference drawer deadline and hold. Within a
sensor condition reuse poses, appearances and timing draws across history
and camera interventions. Sensor changes can affect placement rejection.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from research.drawer_audit import reference_env
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.policy.settings import config


@pytest.mark.skipif("DRAWER_RUN" not in os.environ, reason="requires drawer weights")
@pytest.mark.parametrize("sensors", ["nominal", "delay", "noise"])
@torch.no_grad()
def test_drawer_feedback(sensors):
    run = Path(os.environ["DRAWER_RUN"])
    trained = saved_config(run).lift
    assert trained.drawer.enabled and trained.memory == "gru"
    cfg = config(["recipe=drawer", "lift.eval_seed=807931", "lift.worlds=512"])
    assert cfg.lift.eval_seed not in (trained.seed, trained.eval_seed)
    if sensors == "delay":
        cfg.lift.latency.enabled = True
    if sensors == "noise":
        cfg.lift.dr.scale = 1.
    env = reference_env(cfg, 4)
    net = policy(env, settings=trained).eval()
    net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
    modes = ["live", "frozen", "constant", "reset"] if sensors == "nominal" else ["live"]
    results = {}
    for mode in modes:
        trial = rollout(env, net, "live" if mode == "reset" else mode, False,
                        lift="policy", reset_memory=mode == "reset")
        if mode == "live":
            initial = trial["initial"]
        np.testing.assert_array_equal(initial, trial["initial"])
        results[mode] = {key: int(trial[key].sum()) for key in
                         ("handle_touch", "drawer_open", "pinch", "success", "final", "floor", "solver_limit")}
    record = dict(seed=cfg.lift.eval_seed, worlds=env.n, sensors=sensors, results=results)
    print("FEEDBACK", json.dumps(record))
    (run/f"feedback-{sensors}.json").write_text(json.dumps(record, indent=2)+"\n")
