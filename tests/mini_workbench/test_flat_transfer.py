"""Tests for flat end-to-end continuous one-hot transfer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mini_workbench.env import OBS_DIM
from mini_workbench.flat_transfer import (
    COMP_SLOT_IDX,
    FLAT_METHODS,
    FlatMultitaskPolicy,
    FlatStage2Config,
    run_flat_stage2,
)


def test_flat_policy_zero_inits_unseen_slot_column() -> None:
    pol = FlatMultitaskPolicy(hidden=64)
    col = pol.actor_in.weight[:, OBS_DIM + COMP_SLOT_IDX]
    assert torch.allclose(col, torch.zeros_like(col))
    # Mutate weight then verify reset_for_transfer zeroes it back cleanly
    with torch.no_grad():
        col.fill_(1.23)
    pol.reset_for_transfer(init_log_std=-0.3)
    assert torch.allclose(pol.actor_in.weight[:, OBS_DIM + COMP_SLOT_IDX], torch.zeros_like(col))
    assert torch.allclose(pol.log_std, torch.full((3,), -0.3))


@pytest.mark.parametrize("method", list(FLAT_METHODS))
def test_flat_stage2_methods_smoke(method: str) -> None:
    s1 = FlatMultitaskPolicy(hidden=64)
    cfg = FlatStage2Config(
        task_name="open_and_flip",
        method=method,
        seed=0,
        randomize_layout=False,
        total_env_steps=2_048,
        eval_every_steps=1_024,
        eval_episodes=8,
        num_envs=8,
        rollout_steps=32,
        minibatch_size=64,
        hidden=64,
    )
    summary, hist = run_flat_stage2(cfg, stage1_policy=s1)
    assert summary.method == method
    assert len(hist) >= 2
    assert 0.0 <= summary.final_eval_success <= 1.0
