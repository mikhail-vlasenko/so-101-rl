"""CPU checks for the optional TorchRL wrist learner, independent of Warp."""
import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchrl", reason="install requirements/torchrl.txt for wrist training")
from tensordict import TensorDict

from src.policy.model import Policy
from src.policy.settings import config
from src.training.ppo import PPO, Rehearsal, marginal_kl, minibatches, objective, targets


def test_rehearsal_tracks_top_returns_and_keeps_temporal_order():
    replay = Rehearsal(SimpleNamespace(episodes=2, updates=1), steps=3, batch=6, device="cpu")
    for offset, returns in [(0, [1., 3., 2.]), (10, [5., 0., -1.])]:
        rgb = torch.arange(9)+offset
        batch = TensorDict(dict(rgb=rgb, action=rgb, state=rgb, valid=rgb < 7, critic=rgb),
                           batch_size=[9], device="cpu")
        replay.remember(batch, torch.tensor(returns))
    assert "critic" not in replay.archive.keys()
    assert replay.scores.tolist() == [5., 3.]
    assert replay.archive["rgb"].tolist() == [[10, 13, 16], [1, 4, 7]]


@pytest.mark.parametrize("padded", [False, True])
def test_gae_terminal_deadlines_and_normalization(padded):
    p = SimpleNamespace(gamma=.5, gae_lambda=.5)
    rew = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    val = torch.tensor([[2., 3.], [4., 5.], [6., 7.]])
    valid = torch.tensor([[True, True], [True, True], [False, True]])
    if padded:
        rew[~valid] = val[~valid] = torch.nan
    ret, adv = targets(rew, val, valid if padded else None, p)
    # The first world ends one tick earlier in the padded case. Neither
    # terminal tick may bootstrap from the next rollout's initial value.
    expected = torch.tensor([[2.75, 5.0625], [3., 7.25], [0., 6.]]) if padded else torch.tensor(
        [[3.4375, 5.0625], [5.75, 7.25], [5., 6.]])
    torch.testing.assert_close(ret, expected)
    if padded:
        adv, expected, val = adv[valid], expected[valid], val[valid]
    raw = expected-val
    torch.testing.assert_close(adv, (raw-raw.mean())/raw.std())


def test_timeout_bootstraps_only_nonterminal_worlds():
    p = SimpleNamespace(gamma=.5, gae_lambda=.5)
    # World 0: timed out (live on final tick, terminal=False) -> bootstraps next_val.
    # World 1: succeeded on final tick (live on final tick, terminal=True) -> no bootstrap.
    # World 2: succeeded on tick 0 (padded on tick 1) -> no bootstrap, ignores NaN next_val.
    rew = torch.tensor([[1., 1., 1.], [2., 2., torch.nan]])
    val = torch.tensor([[2., 2., 2.], [4., 4., torch.nan]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    terminal = torch.tensor([False, True, True])
    next_val = torch.tensor([10., 10., torch.nan])
    ret, _ = targets(rew, val, valid, p, next_val=next_val, terminal=terminal)
    # Tick 1: world 0 = 2 + 0.5*10 = 7; world 1 = 2; world 2 = 0.
    # Tick 0: world 0 = 2 + (1 + 0.5*4 - 2) + 0.25*(7 - 4) = 3.75;
    #         world 1 = 2 + (1 + 0.5*4 - 2) + 0.25*(2 - 4) = 2.50;
    #         world 2 = 1.0 (terminated on tick 0).
    expected = torch.tensor([[3.75, 2.5, 1.0], [7.0, 2.0, 0.0]])
    torch.testing.assert_close(ret, expected)
    # Fixed-horizon (valid=None, terminal=None) bootstraps all worlds from next_val.
    fixed_ret, _ = targets(torch.tensor([[1., 1.], [2., 2.]]),
                           torch.tensor([[2., 2.], [4., 4.]]),
                           None, p, next_val=torch.tensor([10., 6.]))
    torch.testing.assert_close(fixed_ret, torch.tensor([[3.75, 3.25], [7.0, 5.0]]))


def test_single_live_tick_cannot_estimate_variance():
    p = SimpleNamespace(gamma=.5, gae_lambda=.5)
    with pytest.raises(ValueError, match="two live ticks"):
        targets(torch.ones(2, 1), torch.zeros(2, 1), torch.tensor([[True], [False]]), p)


def test_tick_baseline_uses_only_live_worlds_and_preserves_critic_targets():
    p = SimpleNamespace(gamma=.99, gae_lambda=.99)
    valid = torch.tensor([[True, True, True], [True, True, False], [True, False, False],
                          [False, False, False]])
    rewards = torch.arange(12.).view(4, 3).masked_fill(~valid, torch.nan)
    values = torch.zeros_like(rewards)
    ordinary, _ = targets(rewards, values, valid, p)
    same, centered = targets(rewards, values, valid, p, center_by_tick=True)
    torch.testing.assert_close(ordinary, same)
    torch.testing.assert_close(centered.masked_fill(~valid, 0).sum(1), torch.zeros(4))
    torch.testing.assert_close(centered[valid].std(), torch.tensor(1.))


@pytest.mark.parametrize("gamma", [.99, .995])
@pytest.mark.parametrize("gae_lambda", [.95, .99])
def test_delayed_reward_credit(gamma, gae_lambda):
    """Isolate a single reward three seconds later at the 15 Hz wrist rate."""
    p = SimpleNamespace(gamma=gamma, gae_lambda=gae_lambda)
    rewards = torch.zeros(46, 2)
    rewards[-1] = 1.
    valid = torch.ones_like(rewards, dtype=torch.bool)
    valid[-1, 1] = False
    ret, _ = targets(rewards, torch.zeros_like(rewards), valid, p)
    assert ret[0, 0].item() == pytest.approx((gamma*gae_lambda)**45, rel=5e-6)
    assert not ret[:, 1].any()


def test_clipped_objective_critic_and_entropy_gradients():
    p = SimpleNamespace(clip=.2, entropy=.01, value_weight=.5)
    critic = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(critic.weight)
    loss = objective(critic, p)
    # Zero-mean unit Gaussians evaluated at one. Ratios outside the clip
    # range must retain their gradients on the unfavorable side only.
    loc = torch.zeros(4, 2, requires_grad=True)
    scale = torch.ones_like(loc, requires_grad=True)
    ratios = torch.tensor([1.5, 1.5, .5, .5])
    batch = TensorDict(dict(
        loc=loc, scale=scale, action=torch.ones_like(loc),
        action_log_prob=-1-math.log(2*math.pi)-ratios.log(),
        advantage=torch.tensor([[1.], [-1.], [1.], [-1.]]),
        critic=torch.full((4, 1), 2.), value_target=torch.zeros(4, 1)), batch_size=[4])
    result = loss(batch)
    assert result["loss_objective"].item() == pytest.approx(.15)
    assert result["loss_critic"].item() == pytest.approx(2.)
    assert result["loss_entropy"].item() == pytest.approx(-p.entropy*(1+math.log(2*math.pi)))
    (result["loss_objective"]+result["loss_critic"]+result["loss_entropy"]).backward()
    torch.testing.assert_close(loc.grad, torch.tensor([0., .375, -.125, 0.])[:, None].expand_as(loc))
    torch.testing.assert_close(scale.grad, torch.full_like(scale, -p.entropy/4))
    torch.testing.assert_close(critic.weight.grad, torch.tensor([[4.]]))


def test_minibatches_replay_valid_prefixes_once_per_epoch():
    p = SimpleNamespace(batch=6, epochs=2)
    valid = torch.tensor([[True]*4, [False, True, True, True], [False, True, False, True]])
    batch = TensorDict(dict(index=torch.arange(12), valid=valid.flatten()), [12], device="cpu")
    samples = list(minibatches(batch, 3, p))
    assert len(samples) == 4
    for start in (0, 2):
        seen = []
        for sample, (positions, size) in samples[start:start+2]:
            assert size == p.batch
            first = sample["index"][:2]
            torch.testing.assert_close(sample["index"], first[positions%2]+4*(positions//2))
            seen.extend(sample["index"].tolist())
        assert sorted(seen) == valid.flatten().nonzero().flatten().tolist()
    with pytest.raises(ValueError, match="complete sequences"):
        list(minibatches(batch, 4, p))


def test_named_metrics_mask_finished_worlds():
    """A two-tick drawer rollout, with one world done after its first tick."""
    w = config(["recipe=drawer", "lift.horizon=1", "lift.episode_ticks=2",
                "lift.ppo.epochs=1", "lift.ppo.batch=4"]).lift

    class Rollout:
        n, limit, height, terminate, desk = 2, 2, .1, True, None
        machine = sort = None
        q = target = torch.zeros(2, 6)
        joints = list(range(6))
        joint_limited = torch.zeros_like(q, dtype=torch.bool)
        table_contact = torch.zeros(2, dtype=torch.bool)
        table_peak_n = table_impulse_ns = torch.zeros(2)
        frames = torch.rand(3, 2, w.size, w.size, 3)
        xyz = torch.zeros(2, 3)
        drawer = SimpleNamespace(touched=torch.tensor([True, True]),
                                 opened=torch.tensor([True, False]),
                                 peak=torch.tensor([.1, .02]))

        def reset(self):
            self.success = torch.zeros(2, dtype=torch.bool)
            self.done = self.success
            self.tick = 0
            self.rgb = self.frames[0].clone()

        def observe(self):
            return torch.zeros(2, 24), torch.zeros(2, 51)

        def step(self, action):
            self.tick += 1
            self.rgb.copy_(self.frames[self.tick])
            self.xyz[0, 2] = .12 if self.tick == 1 else .9
            self.touch = self.grasp = self.free = torch.tensor([True, False])
            self.done = self.success = self.grasp.clone()
            return torch.tensor([2., 1.])

        def check(self):
            assert self.tick == self.limit

    env = Rollout()
    env.w = w
    net = Policy(w, 24, 51)
    with torch.no_grad():
        net.critic[-1].weight.zero_()
        net.critic[-1].bias.fill_(10.)
    learner = PPO(net, w.ppo)
    batch, metrics = learner.collect(env)
    # World 0 terminated on tick 0 (reward 2, no bootstrap -> return 2).
    # World 1 timed out after tick 1 (reward 1 + gamma * 10 -> return 1 + 9.9 = 10.9).
    returns = batch["value_target"].view(2, 2)
    assert returns[0, 0].item() == pytest.approx(2.0)
    assert returns[1, 1].item() == pytest.approx(1.0 + w.ppo.gamma * 10.0)
    assert batch["rgb"].shape == (4, w.size//2, w.size//2, 3)
    torch.testing.assert_close(batch["rgb"], net.prepare(env.frames[:-1].flatten(0, 1)))
    assert metrics["success"] == metrics["short"] == metrics["grasp"] == .5
    assert metrics["active_steps"] == 3 and metrics["return"] == 2.
    assert metrics["peak_z"].item() == pytest.approx(.06)
    assert metrics["drawer_peak_mm"].item() == pytest.approx(60)
    assert metrics["handle_touch"] == 1. and metrics["drawer_open"] == .5
    stats = learner.update(torch.optim.Adam(net.parameters()), batch)
    assert stats["std"] > 0 and stats["kl"] >= 0 and stats["marginal_kl"] >= 0 and stats["loss"].isfinite()
    assert stats["geometry_loss"].isfinite() and stats["geometry_loss"] >= 0


def test_per_task_advantage_normalization_balances_unequal_reward_scales():
    p = SimpleNamespace(gamma=.99, gae_lambda=.95)
    # Task 0 finishes quickly with large rewards; task 1 runs longer with small rewards.
    rew = torch.tensor([[100., 80., 1., 2.],
                        [50., 0., 1., 3.],
                        [0., 0., 2., 4.]])
    val = torch.zeros_like(rew)
    valid = torch.tensor([[True, True, True, True],
                          [True, False, True, True],
                          [False, False, True, True]])
    groups = torch.tensor([0, 0, 1, 1])
    ret_global, _ = targets(rew, val, valid, p)
    ret_grouped, adv = targets(rew, val, valid, p, groups=groups)
    torch.testing.assert_close(ret_grouped, ret_global)
    for g in (0, 1):
        mask = valid & (groups == g)[None, :]
        torch.testing.assert_close(adv[mask].mean(), torch.tensor(0.), atol=1e-6, rtol=0)
        torch.testing.assert_close(adv[mask].std(), torch.tensor(1.), atol=1e-6, rtol=0)
    assert not adv[~valid].any()
    with pytest.raises(ValueError, match="world count"):
        targets(rew, val, valid, p, groups=torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="two live ticks"):
        one_tick = torch.tensor([[True, False], [False, False]])
        targets(torch.ones(2, 2), torch.zeros(2, 2), one_tick, p, groups=torch.tensor([0, 1]))


def test_marginal_kl_matches_exact_gaussian_kl_and_ignores_ar1_rho():
    torch.manual_seed(3)
    old_mean, mean = torch.randn(8, 6), torch.randn(8, 6)
    old_logstd, logstd = torch.randn(8, 6) * 0.3 - 1.0, torch.randn(8, 6) * 0.3 - 1.0
    expected = torch.distributions.kl_divergence(
        torch.distributions.Normal(old_mean, old_logstd.exp()),
        torch.distributions.Normal(mean, logstd.exp()),
    ).sum(-1).mean()
    torch.testing.assert_close(marginal_kl(old_mean, old_logstd, mean, logstd), expected)
    torch.testing.assert_close(marginal_kl(mean, logstd, mean, logstd), torch.tensor(0.), atol=1e-6, rtol=0)


def test_critic_gradient_does_not_crush_policy_gradient():
    torch.manual_seed(17)
    w = config(["lift.horizon=2", "lift.episode_ticks=2", "lift.worlds=2",
                "lift.ppo.batch=4", "lift.ppo.epochs=1", "lift.ppo.lr=0.001"]).lift
    net_small = Policy(w, 24, 48)
    net_huge = Policy(w, 24, 48)
    net_huge.load_state_dict(net_small.state_dict())
    base = TensorDict(dict(
        rgb=torch.rand(4, net_small.rgb_size, net_small.rgb_size, 3),
        state=torch.randn(4, 24),
        critic=torch.randn(4, 48),
        action=torch.randn(4, 6),
        old_mean=torch.zeros(4, 6),
        old_logstd=torch.full((4, 6), math.log(0.32)),
        value_target=torch.zeros(4, 1),
        advantage=torch.tensor([[1.], [-1.], [1.], [-1.]]),
        action_log_prob=torch.zeros(4),
    ), batch_size=[4])
    huge = base.clone()
    huge["value_target"] = torch.full((4, 1), 1000.)
    PPO(net_small, w.ppo).update(torch.optim.Adam(net_small.parameters(), lr=w.ppo.lr), base)
    PPO(net_huge, w.ppo).update(torch.optim.Adam(net_huge.parameters(), lr=w.ppo.lr), huge)
    for (name, p1), (_, p2) in zip(net_small.named_parameters(), net_huge.named_parameters(), strict=True):
        if not name.startswith("critic."):
            torch.testing.assert_close(p1, p2)


def test_global_spread_clamps_logstd_to_bounds():
    w = config(["lift.ppo.adaptive_spread=false", "lift.ppo.spread_min=0.05",
                "lift.ppo.spread_max=0.6"]).lift
    net = Policy(w, 24, 48)
    rgb = torch.rand(2, w.size, w.size, 3)
    state = torch.zeros(2, 24)
    with torch.no_grad():
        net.logstd.fill_(math.log(0.001))
    _, _, _, _, low = net(rgb, state)
    torch.testing.assert_close(low.exp(), torch.full_like(low, 0.05))
    with torch.no_grad():
        net.logstd.fill_(math.log(2.0))
    _, _, _, _, high = net(rgb, state)
    torch.testing.assert_close(high.exp(), torch.full_like(high, 0.6))


def test_rehearsal_works_with_privileged_critic_and_fixed_horizon():
    torch.manual_seed(5)
    w = config(["lift.horizon=2", "lift.episode_ticks=2", "lift.worlds=4",
                "lift.ppo.batch=4", "lift.ppo.epochs=1",
                "lift.ppo.rehearsal.updates=1", "lift.ppo.rehearsal.episodes=2"]).lift
    net = Policy(w, 24, 48)
    assert not net.sensors_only
    learner = PPO(net, w.ppo)
    batch = TensorDict(dict(
        rgb=torch.rand(8, net.rgb_size, net.rgb_size, 3),
        state=torch.randn(8, 24),
        critic=torch.randn(8, 48),
        action=torch.randn(8, 6),
        old_mean=torch.zeros(8, 6),
        old_logstd=torch.full((8, 6), math.log(0.32)),
        value_target=torch.randn(8, 1),
        advantage=torch.randn(8, 1),
        action_log_prob=torch.zeros(8),
    ), batch_size=[8])
    learner.rehearsal.remember(batch, torch.tensor([1., 4., 2., 3.]))
    stats = learner.update(torch.optim.Adam(net.parameters(), lr=w.ppo.lr), batch)
    assert stats["imitation_mse"].isfinite() and stats["archive_return"].item() == pytest.approx(3.5)


def test_geometry_head_scoping_and_checkpoint_transfer():
    lift = Policy(config(["recipe=staged"]).lift, 24, 51)
    assert lift.geometry is not None
    assert Policy(config(["recipe=staged", "lift.ppo.geometry_weight=0"]).lift, 24, 51).geometry is None
    assert Policy(config(["recipe=sort"]).lift, 28, 56).geometry is None
    assert Policy(config(["recipe=drawer_visual"]).lift, 24, 54).geometry is None
    # Transfer cleanly between geometry-supervised lift and zero-geometry targets.
    child = Policy(config(["recipe=staged", "lift.ppo.geometry_weight=0"]).lift, 24, 51)
    assert child.initialize(lift.state_dict()) == "transfer"
    reloaded = Policy(config(["recipe=staged"]).lift, 24, 51)
    assert reloaded.initialize(child.state_dict()) == "transfer"


def test_done_head_and_gated_bn_rnd_work_in_ppo_collect_and_update():
    from src.training.curiosity import GatedBNRND

    w = config(["recipe=staged", "lift.horizon=2", "lift.episode_ticks=4", "lift.hold_ticks=2",
                "lift.ppo.epochs=1", "lift.ppo.batch=8", "lift.ppo.done_weight=0.1",
                "lift.ppo.done_threshold=0.5", "lift.curiosity.method=rnd_bn_gated",
                "lift.curiosity.gate_sr=0.5"]).lift
    net = Policy(w, 24, 51)
    assert net.done is not None
    # Transfer cleanly between done-enabled and done-disabled checkpoints.
    plain = Policy(config(["recipe=staged"]).lift, 24, 51)
    assert plain.done is None
    assert net.initialize(plain.state_dict()) == "transfer"
    assert plain.initialize(net.state_dict()) == "transfer"

    class LiftRollout:
        n, limit, height, terminate, desk = 2, 4, .1, True, None
        machine = sort = drawer = None
        q = target = torch.zeros(2, 6)
        joints = list(range(6))
        joint_limited = torch.zeros_like(q, dtype=torch.bool)
        table_contact = torch.zeros(2, dtype=torch.bool)
        table_peak_n = table_impulse_ns = torch.zeros(2)
        frames = torch.rand(5, 2, w.size, w.size, 3)
        xyz = torch.zeros(2, 3)
        required = 2

        def reset(self):
            self.success = torch.zeros(2, dtype=torch.bool)
            self.done = self.success
            self.streak = torch.zeros(2, dtype=torch.int)
            self.tick = 0
            self.rgb = self.frames[0].clone()

        @property
        def done_target(self):
            return self.streak >= 1

        def physics_state(self):
            return torch.full((2, 8), float(self.tick))

        def observe(self):
            return torch.zeros(2, 24), torch.zeros(2, 51)

        def step(self, action):
            self.tick += 1
            self.rgb.copy_(self.frames[self.tick])
            self.touch = self.grasp = self.free = torch.tensor([True, False])
            self.streak = torch.tensor([self.tick, 0], dtype=torch.int)
            self.success = self.streak >= self.required
            self.done = self.success.clone()
            return torch.tensor([1., 0.])

        def check(self):
            assert self.tick == self.limit

    env = LiftRollout()
    env.w = w
    curiosity = GatedBNRND(w.curiosity, state_dim=8, device="cpu", seed=w.seed)
    learner = PPO(net, w.ppo, curiosity)
    batch, metrics = learner.collect(env)
    assert batch["done_target"].view(4, 2)[:, 0].tolist()[:2] == [False, True]
    assert metrics["curiosity_gate"].item() == pytest.approx(1.0)
    assert metrics["bonus"] >= 0 and metrics["prediction_loss"] >= 0
    assert "done_valid_stop" in metrics and "done_false_stop" in metrics
    # After observing 50% success with gate_sr=0.5, the next rollout is gated to 0.
    assert curiosity.gate().item() == pytest.approx(0.0)
    stats = learner.update(torch.optim.Adam(net.parameters()), batch)
    assert stats["done_loss"].isfinite() and stats["done_loss"] >= 0
    assert net.done.weight.grad.norm() > 0


def test_advantage_follows_acting_prompt_across_handoff_without_cutting_returns():
    p = SimpleNamespace(gamma=.9, gae_lambda=.95)
    commands = torch.tensor([[0, 1], [0, 1], [1, 0]])
    reward = torch.tensor([[10., 1.], [20., 2.], [3., 30.]])
    values = torch.zeros_like(reward)
    direct, _ = targets(reward, values, None, p)
    ret, adv = targets(reward, values, None, p, groups=commands)
    torch.testing.assert_close(ret, direct)
    for i in (0, 1):
        rows = commands == i
        torch.testing.assert_close(adv[rows], (ret[rows]-ret[rows].mean())/ret[rows].std())
