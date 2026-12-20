"""Held-out policy-only lifts with and without history on matched starts.

Set WRIST_MEMORY to a staged run directory and WRIST_CHECKPOINT to the
checkpoint filename. Use WRIST_EVAL_SEED to repeat on a new set of starts.
"""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.policy.settings import config
from src.sim.env import LiftEnv, setup
from src.training.curriculum import apply_level


@pytest.mark.skipif("WRIST_MEMORY" not in os.environ, reason="requires a staged checkpoint")
@pytest.mark.parametrize("stage", ["easy", "workspace", "randomized"])
@torch.no_grad()
def test_memory(stage):
    run = Path(os.environ["WRIST_MEMORY"])
    checkpoint = run/os.environ["WRIST_CHECKPOINT"]
    cfg = saved_config(run)
    w = cfg.lift
    if "WRIST_EVAL_SEED" in os.environ:
        w.eval_seed = int(os.environ["WRIST_EVAL_SEED"])
    assert w.seed != w.eval_seed and w.episode_ticks and w.curriculum.enabled
    cfg.lift_env.max_steps = w.episode_ticks
    setup(w.eval_seed)
    # Only the training scene builds an above-sponge bank. Regenerate it
    # from the evaluation seed and score the same continuous hold offline.
    if stage == "easy":
        w.seed = w.eval_seed
        if not w.curriculum.easy_start_updates:
            # Workspace-only continuations skip building this bank altogether.
            w.curriculum.easy_start_updates = config().lift.curriculum.easy_start_updates
    env = LiftEnv(copy.deepcopy(cfg), evaluation=stage != "easy")
    if stage != "randomized":
        apply_level(env, w, 0.)
    env.easy_count = env.n if stage == "easy" else 0
    net = policy(env).eval()
    assert net.memory is not None
    net.load_state_dict(torch.load(checkpoint, weights_only=True))
    live = rollout(env, net, "live", False, lift="policy")
    reset = rollout(env, net, "live", False, lift="policy", reset_memory=True)
    for key in ("initial", "half"):
        np.testing.assert_array_equal(live[key], reset[key])
    for trial in (live, reset):
        np.testing.assert_array_equal(trial["by_deadline"], trial["success"])
    won, cleared = live["success"], reset["success"]
    row = dict(stage=stage, checkpoint=checkpoint.name, seed=w.eval_seed,
               ticks=w.episode_ticks, worlds=env.n, lifts=int(won.sum()),
               reset_lifts=int(cleared.sum()), only_live=int((won & ~cleared).sum()),
               only_reset=int((cleared & ~won).sum()), short=int(live["short"].sum()),
               solver_limit=int(live["solver_limit"].sum()))
    dest = run/f"memory_{checkpoint.stem}_{w.eval_seed}"
    dest.mkdir(exist_ok=True)
    (dest/f"{stage}.json").write_text(json.dumps(row, indent=2)+"\n")
    print(row, flush=True)
