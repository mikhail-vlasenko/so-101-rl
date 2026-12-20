"""Exploration rewards must be causal, masked and independent of policy sampling."""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.training.curiosity import Curiosity


def settings(method):
    cfg = OmegaConf.load(Path("conf/config.yaml")).lift.drawer.curiosity
    cfg.method = method
    return cfg


def test_counts_only_reward_first_visit_and_decay():
    cfg = settings("counts")
    cfg.prior = 1
    curiosity = Curiosity(cfg, "cpu", 20)
    trace = torch.zeros(7, 1, 10)
    trace[1:, 0, 3] = torch.tensor([.11, .11, .01, .11, .91, 1.])
    trace[1:, 0, 7] = .21
    trace[1:, 0, 9] = 1
    valid = torch.tensor([[True]]*5 + [[False]])
    first, _ = curiosity.score(None, None, trace, valid, .8)
    torch.testing.assert_close(first[:, 0], torch.tensor([1., 0, 0, 0, 10, 0]))
    second, _ = curiosity.score(None, None, trace, valid, .8)
    torch.testing.assert_close(second, first/2**.5)
    assert curiosity.milestones.counts[0, -1] == 0
    fixed = Curiosity(settings("fixed"), "cpu", 20)
    for _ in range(2):
        result, _ = fixed.score(None, None, trace, valid, .8)
        torch.testing.assert_close(result, first)


def test_disagreement_precedes_learning_and_shrinks():
    torch.manual_seed(13)
    rng = torch.get_rng_state()
    obj = Curiosity(settings("ensemble"), "cpu", 1)
    assert torch.equal(torch.get_rng_state(), rng)
    state = torch.ones(8, 24, 24)
    trace = torch.zeros(9, 24, 10)
    actions = torch.zeros(8, 24, 6)
    valid = torch.ones(8, 24, dtype=torch.bool)
    valid[5:, 0] = False
    trace[6:, 0] = float("nan")
    with torch.no_grad():
        first, error = obj.score(state, actions, trace, valid, .8)
        for _ in range(40):
            final, final_error = obj.score(state, actions, trace, valid, .8)
    assert not first[:2].any() and not first[~valid].any()
    assert first[2, 0] > 0
    assert final.mean() < first.mean()/2
    assert final_error < error/10
    assert torch.equal(torch.get_rng_state(), rng)


def test_posterior_learns_even_with_noisy_outcomes():
    cfg = settings("dirichlet")
    cfg.cap = 1.
    cfg.horizon = 1
    cfg.concentration = .5
    cur = Curiosity(cfg, "cpu", 22)
    trace = torch.zeros(3, 10, 10)
    # One touch in half the episodes, second tick is padding.
    trace[1, :5, 8] = 1
    valid = torch.zeros(2, 10, dtype=torch.bool)
    valid[0] = True
    actions = torch.ones(2, 10, 6)
    before, _ = cur.score(None, actions, trace, valid, .8)
    expected = (.8/3.5)**.5
    torch.testing.assert_close(before, valid*expected)
    after, _ = cur.score(None, actions, trace, valid, .8)
    p = torch.tensor([5.5, 5.5, .5, .5, .5])/12.5
    torch.testing.assert_close(after, valid*((1-p.square().sum())/13.5).sqrt())
    unseen, _ = cur.score(None, -actions, trace, valid, .8)
    torch.testing.assert_close(unseen, before)


@pytest.mark.parametrize("method", ["ensemble", "dirichlet", "counts"])
def test_shuffle_preserves_live_rewards(method):
    cfg = settings(method)
    state, actions, trace = torch.randn(10, 8, 24), torch.randn(10, 8, 6), torch.rand(11, 8, 10)
    valid = torch.ones(10, 8, dtype=torch.bool)
    valid[5:, 1:] = False
    normal, _ = Curiosity(cfg, "cpu", 2).score(state, actions, trace, valid, .8)
    cfg.shuffle = True
    shuffled, _ = Curiosity(cfg, "cpu", 2).score(state, actions, trace, valid, .8)
    assert not shuffled[~valid].any()
    torch.testing.assert_close(normal[valid].sort().values, shuffled[valid].sort().values)
    assert not torch.equal(normal, shuffled)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp and CUDA")
def test_ppo_bonus_keeps_same_first_actions_and_task_returns():
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.policy.model import policy
    from src.policy.settings import config
    from src.sim.env import LiftEnv, setup
    from src.training.ppo import PPO

    cfg = config(["recipe=drawer", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256"])
    env = LiftEnv(cfg)
    net = policy(env)
    setup(15)
    batch, metrics = PPO(net, cfg.lift.ppo).collect(env)
    for method in ("ensemble", "dirichlet", "counts"):
        setup(15)
        cur = Curiosity(settings(method), net.logstd.device, cfg.lift.seed)
        other, stats = PPO(net, cfg.lift.ppo, cur).collect(env)
        torch.testing.assert_close(batch["action"], other["action"])
        # The bonus changes critic targets, but must leave physical outcomes unchanged.
        physical = metrics.keys() - {"explained_variance"}
        torch.testing.assert_close({k: metrics[k] for k in physical}, {k: stats[k] for k in physical})
        assert stats["bonus"] >= 0 and all(x.isfinite() for x in stats.values())
        if method == "ensemble":
            assert stats["bonus"] > 0
            assert not torch.equal(batch["value_target"], other["value_target"])
