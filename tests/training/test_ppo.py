"""CPU checks for the optional TorchRL wrist learner, independent of Warp."""
import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchrl", reason="install requirements/torchrl.txt for wrist training")
from tensordict import TensorDict

from src.training.ppo import Rehearsal, minibatches, objective, targets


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


@pytest.mark.parametrize("mode", ["native", "area2", "detail2"])
def test_prepared_replay_shares_mask_features_and_gradients(mode):
    """The joint pass must match separately scoring the raw policy and decoder."""
    pytest.importorskip("mujoco_warp")
    from src.sim.env import config
    from src.train import Policy, Segmentation

    torch.manual_seed(3)
    w = config([f"lift.input_mode={mode}", "lift.size=32"]).lift
    net = Policy(w, 12, 24)
    decoder = Segmentation(net)
    raw = torch.rand(6, w.size, w.size, 3, requires_grad=True)
    state = torch.randn(6, 12)
    # Exercise the recurrent path beyond its zero-initialized action head.
    torch.nn.init.normal_(net.readout.weight, std=.1)
    reference = net(raw, state, steps=3)
    masks = decoder(net, raw)
    labels = torch.rand_like(masks)

    def gradients(outputs, logits):
        objective = outputs[0].mean() + decoder.loss(logits, labels)
        return torch.autograd.grad(objective, [raw, *net.image.parameters(),
                                               *net.correction.encoder.parameters(),
                                               *decoder.parameters()])

    expected = gradients(reference, masks)
    prepared = net.prepare(raw)
    if mode == "area2":
        torch.testing.assert_close(prepared, raw.view(6, 16, 2, 16, 2, 3).mean((2, 4)))
    else:
        torch.testing.assert_close(prepared, raw)
    calls = []
    convolutions = [layer for layer in net.modules() if isinstance(layer, torch.nn.Conv2d)]
    hooks = [layer.register_forward_hook(lambda m, x, y: calls.append(m)) for layer in convolutions]
    output = net.forward_prepared(prepared, state, steps=3, decoder=decoder)
    for hook in hooks:
        hook.remove()
    assert all(calls.count(layer) == 1 for layer in convolutions)
    torch.testing.assert_close(output[:5], reference)
    torch.testing.assert_close(output[-1], masks)
    torch.testing.assert_close(gradients(output, output[-1]), expected)


def test_named_metrics_mask_finished_worlds():
    """A two-tick drawer rollout, with one world done after its first tick."""
    pytest.importorskip("mujoco_warp")
    from src.sim.env import config
    from src.train import Policy
    from src.training.ppo import PPO

    w = config(["recipe=drawer", "lift.horizon=1", "lift.episode_ticks=2",
                "lift.ppo.epochs=1", "lift.ppo.batch=4"]).lift

    class Rollout:
        n, limit, height, terminate, desk = 2, 2, .1, True, None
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
            self.grasp = torch.tensor([True, False])
            self.done = self.success = self.grasp.clone()
            return torch.tensor([2., 1.])

        def check(self):
            assert self.tick == self.limit

    env = Rollout()
    env.w = w
    net = Policy(w, 24, 51)
    learner = PPO(net, w.ppo)
    batch, metrics = learner.collect(env)
    assert batch["rgb"].shape == (4, w.size//2, w.size//2, 3)
    torch.testing.assert_close(batch["rgb"], net.prepare(env.frames[:-1].flatten(0, 1)))
    assert metrics["success"] == metrics["short"] == metrics["grasp"] == .5
    assert metrics["active_steps"] == 3 and metrics["return"] == 2.
    assert metrics["peak_z"].item() == pytest.approx(.06)
    assert metrics["drawer_peak_mm"].item() == pytest.approx(60)
    assert metrics["handle_touch"] == 1. and metrics["drawer_open"] == .5
    stats = learner.update(torch.optim.Adam(net.parameters()), batch)
    assert stats["std"] > 0 and stats["kl"] >= 0 and stats["loss"].isfinite()
