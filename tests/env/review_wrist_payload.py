"""Frozen camera mass and checker contrast comparison on identical starts.

Set WRIST_RUN to a mounted delayed lift checkpoint and WRIST_LIGHT_RUN
to the run with the lighter module. Only the two camera masses transfer.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from research.eval_wrist import report, rollout, saved_config
from research.train_wrist import policy, setup
from research.wrist import Wrist


@pytest.mark.skipif("WRIST_LIGHT_RUN" not in os.environ, reason="requires mounted checkpoints")
def test_payload_transfer():
    run = Path(os.environ["WRIST_RUN"])
    light = saved_config(Path(os.environ["WRIST_LIGHT_RUN"])).wrist.mount
    seeds = [93217, 96233]
    trials = {"mounted": [], "light": [], "plain": []}
    for seed in seeds:
        for name, rows in trials.items():
            cfg = saved_config(run)
            w = cfg.wrist
            w.eval_seed = seed
            assert w.mount.enabled and w.checker.enabled and w.latency.enabled
            if name == "light":
                assert light.board_kg + light.lens_kg < w.mount.board_kg + w.mount.lens_kg
                w.mount.board_kg, w.mount.lens_kg = light.board_kg, light.lens_kg
            elif name == "plain":
                grid = w.checker
                grid.dark = grid.light = (grid.dark + grid.light)/2
            setup(seed)
            env = Wrist(cfg, evaluation=True)
            net = policy(env).eval()
            net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
            data = rollout(env, net, "live", False, lift="recovery")
            lighting = torch.cat((env.lighting.diffuse, env.lighting.direction, env.lighting.table), 1)
            inputs = (data["initial"], data["half"], lighting.cpu().numpy())
            if name == "mounted":
                reference = inputs
            else:
                for a, b in zip(inputs, reference, strict=True):
                    np.testing.assert_array_equal(a, b)
            rows.append({k: v for k, v in data.items() if v.ndim == 1})
            print(seed, name, data["success"].mean(), flush=True)
            del env, net
    results = {}
    for name, rows in trials.items():
        pooled = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        results[name] = dict(report(pooled, slice(None)), successes=int(pooled["success"].sum()),
                             episodes=len(pooled["success"]))
    (run/"payload_comparison.json").write_text(json.dumps(dict(seeds=seeds, cases=results), indent=2)+"\n")
