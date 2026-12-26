"""Tests for flat end-to-end continuous one-hot transfer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mini_workbench.curiosity import RNDDecaying
from mini_workbench.env import MiniWorkbenchEnv, OBS_DIM
from mini_workbench.flat_transfer import (
    COMP_SLOT_IDX,
    FLAT_METHODS,
    FlatMultitaskPolicy,
    FlatStage2Config,
    NovelStateArchive,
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


def test_novel_state_archive_diversity_and_sampling() -> None:
    env = MiniWorkbenchEnv(num_envs=4, task_name="unlock_open_flip", seed=5)
    snaps = [env.snapshot_states()]
    obs_batch = np.zeros((4, OBS_DIM), dtype=np.float32)
    obs_batch[0, 0] = 0.0
    obs_batch[1, 0] = 0.05  # duplicate of 0 (< min_obs_dist)
    obs_batch[2, 0] = 1.0   # distinct
    obs_batch[3, 0] = -1.0  # terminal, must be rejected
    raw_err = np.array([0.8, 0.9, 0.7, 10.0], dtype=np.float32)
    non_done = np.array([True, True, True, False], dtype=bool)

    archive = NovelStateArchive(capacity=8, min_obs_dist=0.35)
    admitted = archive.admit_batch(obs_batch, raw_err, non_done, snaps, num_envs=4)
    assert admitted == 2
    assert archive.size == 2

    rng = np.random.default_rng(0)
    sampled = archive.sample_snapshots(3, rng)
    assert len(sampled) == 3
    assert int(archive.visits[:2].sum()) == 3


def test_rnd_decaying_update_proportion_subsamples() -> None:
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(512, OBS_DIM)).astype(np.float32)
    fast = RNDDecaying(OBS_DIM, update_epochs=1, update_proportion=1.0, seed=0)
    slow = RNDDecaying(OBS_DIM, update_epochs=1, update_proportion=0.0625, seed=0)
    for _ in range(8):
        _, e_fast = fast.score_and_update(obs, train=True)
        _, e_slow = slow.score_and_update(obs, train=True)
    # Slow-fit RND decays noticeably slower than full-batch RND on identical stream
    assert e_slow > e_fast
