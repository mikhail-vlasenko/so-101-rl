"""CPU checks for the optional TorchRL wrist learner, independent of Warp."""
import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchrl", reason="install requirements/torchrl.txt for wrist training")
from tensordict import TensorDict

from src.ppo import Rehearsal, minibatches, objective, residual_rewards, targets


@pytest.mark.parametrize("gamma", [.99, 1.])
def test_time_prior_preserves_discounted_return_differences(gamma):
    rewards = torch.tensor([[-.4, -.4, 1.], [-.4, 1., 0.], [-.4, 0., 0.]])
    valid = rewards != 0
    adjusted = residual_rewards(rewards, valid, gamma, -.4)
    discount = gamma**torch.arange(len(rewards))
    torch.testing.assert_close(discount @ (adjusted-rewards), torch.full((3,), .4*discount.sum()))
    torch.testing.assert_close(adjusted[:, 0], torch.zeros(3))
    assert not adjusted[~valid].any()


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
