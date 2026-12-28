"""Exploration rewards must be causal, masked and independent of policy sampling."""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.training.curiosity import Curiosity, GatedBNRND


def settings(method):
    cfg = OmegaConf.load(Path("conf/config.yaml")).lift.drawer.curiosity
    cfg.method = method
    return cfg


def generic_settings(**overrides):
    cfg = OmegaConf.load(Path("conf/config.yaml")).lift.curiosity
    cfg.method = "rnd_bn_gated"
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


def test_gated_bn_rnd_is_causal_masked_and_gates_down_with_success():
    torch.manual_seed(19)
    rng = torch.get_rng_state()
    cfg = generic_settings(gate_sr=0.5, gate_window=4, update_proportion=1.0, lr=0.005, width=32, features=16)
    rnd = GatedBNRND(cfg, state_dim=6, device="cpu", seed=7)
    assert torch.equal(torch.get_rng_state(), rng)

    # Constant state with tiny solver micro-jitter plus one padded NaN tail.
    base = torch.zeros(6, 16, 6)
    base[:, :, :3] = torch.randn(6, 16, 3) * 0.5
    base[:, :, 3] = torch.randn(6, 16) * 1e-5
    valid = torch.ones(6, 16, dtype=torch.bool)
    valid[3:, 0] = False
    base[3:, 0] = float("nan")

    rng = torch.get_rng_state()
    bonus, first_loss, gate = rnd.score(base, valid)
    assert torch.equal(torch.get_rng_state(), rng)
    assert gate.item() == pytest.approx(1.0)
    assert not bonus[~valid].any()
    assert (bonus[valid] >= 0).all() and (bonus[valid] <= cfg.weight * cfg.cap + 1e-6).all()
    assert bonus[valid].sum() > 0

    for _ in range(30):
        _, latest_loss, _ = rnd.score(base, valid)
    assert latest_loss < first_loss / 3

    # Unseen physical displacement produces higher bonus than familiar states.
    probe = base.clone()
    probe[2, 1, 4] = 2.0
    probe_bonus, _, _ = rnd.score(probe, valid)
    assert probe_bonus[2, 1] > probe_bonus[valid].mean()

    # Rolling success linearly gates curiosity down to zero and re-opens if success drops.
    rnd.observe_success(torch.tensor(0.25))
    assert rnd.gate().item() == pytest.approx(0.5)
    for _ in range(4):
        rnd.observe_success(torch.tensor(0.60))
    gated_bonus, _, zero_gate = rnd.score(probe, valid)
    assert zero_gate.item() == 0.0
    assert (gated_bonus == 0).all()
    for _ in range(4):
        rnd.observe_success(torch.tensor(0.10))
    assert rnd.gate().item() == pytest.approx(0.8)


def test_gated_bn_rnd_per_group_gates_independently():
    torch.manual_seed(29)
    cfg = generic_settings(gate_sr=0.5, gate_window=2, update_proportion=1.0, width=32, features=16)
    rnd = GatedBNRND(cfg, state_dim=6, device="cpu", seed=11, num_groups=3)
    trace = torch.randn(4, 6, 6)
    valid = torch.ones(4, 6, dtype=torch.bool)
    # Worlds 0..2 run group 0 (easy), worlds 3..5 run group 1 (hard); group 2 is unseen holdout.
    groups = torch.tensor([0, 0, 0, 1, 1, 1]).expand(4, 6).clone()
    wins = torch.tensor([True, True, True, False, False, False])
    for _ in range(2):
        rnd.observe_success(wins.float().mean(), wins=wins, groups=groups[-1])
    torch.testing.assert_close(rnd.gates(), torch.tensor([0.0, 1.0, 1.0]))
    # Mean gate averages only seen groups (0 and 1 -> 0.5), ignoring unseen group 2.
    assert rnd.gate().item() == pytest.approx(0.5)
    # World 0 switches from solved group 0 -> unsolved group 1 at tick 2.
    groups[2:, 0] = 1
    bonus, _, mean_gate = rnd.score(trace, valid, groups=groups)
    assert (bonus[:2, 0] == 0).all() and (bonus[:, 1:3] == 0).all()
    assert bonus[:, 3:].sum() > 0
    assert (bonus[2:, 0] >= 0).all()
    assert mean_gate.item() == pytest.approx(14 / 24)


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
