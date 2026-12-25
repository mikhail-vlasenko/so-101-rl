"""Tests for curiosity modules, bottleneck metrics, and Stage 2 runners."""

from __future__ import annotations

import numpy as np
import pytest

from mini_workbench.atomic import AtomicSkillPolicy
from mini_workbench.curiosity import EpisodicNovelty, NovelDDecaying, RNDBatchNorm, RNDDecaying
from mini_workbench.env import OBS_DIM
from mini_workbench.metrics import EvalPoint, summarize_run
from mini_workbench.stage2 import Stage2Config, SuccessEpisodeBuffer, run_stage2


def test_rnd_decaying_decays_while_batchnorm_does_not() -> None:
    rng = np.random.default_rng(0)
    fixed_states = rng.normal(0.0, 1.0, size=(256, OBS_DIM)).astype(np.float32)

    dec = RNDDecaying(OBS_DIM, coef=0.1, lr=2e-3, update_epochs=4, seed=1)
    bn = RNDBatchNorm(OBS_DIM, coef=0.1, lr=2e-3, update_epochs=4, seed=1)

    dec_first, dec_raw_first = dec.score_and_update(fixed_states, train=True)
    bn_first, bn_raw_first = bn.score_and_update(fixed_states, train=True)
    for _ in range(25):
        dec_last, dec_raw_last = dec.score_and_update(fixed_states, train=True)
        bn_last, bn_raw_last = bn.score_and_update(fixed_states, train=True)

    # Raw error drops dramatically in both
    assert dec_raw_last < 0.1 * dec_raw_first
    assert bn_raw_last < 0.1 * bn_raw_first
    # Decaying RND normalized bonus shrinks sharply; batch-norm bonus stays elevated
    assert float(dec_last.mean()) < 0.15 * float(dec_first.mean())
    assert float(bn_last.mean()) > 0.60 * float(bn_first.mean())


def test_episodic_novelty_rewards_new_state_and_resets_on_done() -> None:
    ep = EpisodicNovelty(OBS_DIM, num_envs=2, coef=0.1, seed=0)
    s0 = np.zeros((2, OBS_DIM), dtype=np.float32)
    s1 = np.ones((2, OBS_DIM), dtype=np.float32)
    ep.seed_initial(s0)

    # Same state -> ~0 novelty; novel state -> positive novelty
    b_same = ep.score_step(s0, np.array([False, False]))
    assert np.all(b_same < 1e-5)

    b_new = ep.score_step(s1, np.array([True, False]))
    assert np.all(b_new > 0.01)

    # Env 0 was reset (memory cleared -> 0 until re-seeded); env 1 already saw s1 -> ~0
    ep.seed_initial(s0[:1], env_ids=np.array([0]))
    b_after = ep.score_step(s1, np.array([False, False]))
    assert b_after[0] > 0.01
    assert b_after[1] < 1e-5


def test_sil_buffer_computes_discounted_returns() -> None:
    buf = SuccessEpisodeBuffer(max_transitions=32)
    obs_list = [np.full(OBS_DIM, i, dtype=np.float32) for i in range(3)]
    buf.add_episode(obs_list, [0, 1, 2], [0.0, 0.0, 1.0], gamma=0.9)
    assert buf.size == 3
    np.testing.assert_allclose(buf.ret[:3], [0.81, 0.9, 1.0], atol=1e-5)


def test_summarize_run_separates_discovery_conversion_and_collapse() -> None:
    # Discovered at 10k, converted to 0.90 at 30k, then collapsed to 0.20 at the end
    hist = [
        EvalPoint(0, 0, 0, 0.0, 0.2, 0.10, 0.5),
        EvalPoint(10_000, 100, 1, 0.05, 0.2, 0.10, 0.4),
        EvalPoint(20_000, 200, 5, 0.45, 0.1, 0.09, 0.3),
        EvalPoint(30_000, 300, 20, 0.90, 0.05, 0.09, 0.2),
        EvalPoint(40_000, 400, 35, 0.30, 0.50, 0.09, 0.1),
        EvalPoint(50_000, 500, 40, 0.20, 0.60, 0.09, 0.05),
        EvalPoint(60_000, 600, 42, 0.15, 0.70, 0.09, 0.02),
    ]
    summary = summarize_run(
        task="unlock_open_pick_place",
        method="ppo_rnd_batchnorm",
        seed=0,
        total_env_steps=60_000,
        first_success_step=10_000,
        first_success_episode=100,
        total_train_successes=42,
        eval_history=hist,
    )
    assert summary.discovered is True
    assert summary.steps_to_first_success == 10_000
    assert summary.converted_80 is True
    assert summary.steps_from_discovery_to_80 == 20_000
    assert summary.successes_before_eval_80 == 20
    assert summary.peak_eval_success == pytest.approx(0.90)
    assert summary.collapsed is True
    assert summary.retention_drop > 0.60
    assert summary.late_distractor_rate > 0.50


@pytest.mark.parametrize(
    "method",
    [
        "scratch_ppo",
        "ppo",
        "ppo_rnd",
        "ppo_rnd_batchnorm",
        "ppo_episodic",
        "ppo_episodic_gated",
        "ppo_noveld",
        "ppo_sil",
        "ppo_rnd_sil",
        "sac",
        "sac_rnd",
        "sac_rnd_suc",
    ],
)
def test_stage2_methods_smoke(method: str) -> None:
    atomic = AtomicSkillPolicy()
    cfg = Stage2Config(
        task_name="unlock_open_flip",
        method=method,
        seed=0,
        randomize_layout=True,
        total_env_steps=4_096,
        eval_every_steps=2_048,
        eval_episodes=8,
        num_envs=8,
        ppo_rollout_macro=8,
        sac_batch_size=32,
        sac_updates_per_macro=1,
    )
    summary, hist = run_stage2(cfg, atomic_policy=atomic)
    assert summary.method == method
    assert len(hist) >= 2
    assert 0.0 <= summary.final_eval_success <= 1.0


def test_noveld_decaying_decays_over_repeated_states() -> None:
    rng = np.random.default_rng(3)
    s0 = rng.normal(0.0, 1.0, size=(128, OBS_DIM)).astype(np.float32)
    s1 = s0 + rng.normal(0.0, 0.5, size=(128, OBS_DIM)).astype(np.float32)
    ep_w = np.ones(128, dtype=np.float32)
    nd = NovelDDecaying(OBS_DIM, num_envs=4, coef=0.25, lr=2e-3, update_epochs=4, seed=1)
    first, raw0 = nd.score_batch_and_update(s0, s1, ep_w, train=True)
    for _ in range(25):
        last, raw1 = nd.score_batch_and_update(s0, s1, ep_w, train=True)
    assert raw1 < 0.1 * raw0
    assert float(last.mean()) < 0.2 * float(first.mean())
