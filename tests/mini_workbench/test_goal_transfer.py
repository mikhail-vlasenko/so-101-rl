"""Tests for flat goal-representation transfer (onehot, goal_obs, goal_substate, goal_contrastive)."""

from __future__ import annotations

import numpy as np
import pytest

from mini_workbench.env import ATOMIC_SKILLS, COMPOSITIONAL_TASKS, OBS_DIM
from mini_workbench.goal_transfer import (
    GOAL_REPS,
    GoalConditionedFlatPolicy,
    GoalStage2Config,
    evaluate_zeroshot_tail,
    run_goal_stage2,
    sample_goal_observations,
    task_substate_goal,
)


@pytest.mark.parametrize("task_name", list(ATOMIC_SKILLS) + list(COMPOSITIONAL_TASKS))
def test_sample_goal_observations_valid(task_name: str) -> None:
    obs = sample_goal_observations(task_name, count=8, seed=123)
    assert obs.shape == (8, OBS_DIM)
    assert np.all(np.isfinite(obs))


@pytest.mark.parametrize("task_name", list(ATOMIC_SKILLS) + list(COMPOSITIONAL_TASKS))
def test_task_substate_goal_sparse_mask(task_name: str) -> None:
    init_obs = np.zeros((4, OBS_DIM), dtype=np.float32)
    mask, target = task_substate_goal(task_name, init_obs)
    assert mask.shape == (4, OBS_DIM)
    assert target.shape == (4, OBS_DIM)
    # Every task specifies only 1-2 terminal outcome dims (never full scene or intermediate milestones)
    active_dims = int(mask[0].sum())
    assert 1 <= active_dims <= 2


@pytest.mark.parametrize("goal_rep", list(GOAL_REPS))
def test_goal_stage2_smoke(goal_rep: str) -> None:
    s1 = GoalConditionedFlatPolicy(goal_rep=goal_rep, hidden=64)
    zs = evaluate_zeroshot_tail(s1, seed=0)
    assert set(zs.keys()) == {"unlock_open_flip", "unlock_open_pick_place"}

    cfg = GoalStage2Config(
        task_name="unlock_open_flip",
        goal_rep=goal_rep,
        seed=0,
        total_env_steps=2_048,
        eval_every_steps=1_024,
        eval_episodes=8,
        num_envs=8,
        rollout_steps=32,
        minibatch_size=64,
        hidden=64,
    )
    summary, hist = run_goal_stage2(cfg, stage1_policy=s1)
    assert summary.method == goal_rep
    assert len(hist) >= 2
    assert 0.0 <= summary.final_eval_success <= 1.0
