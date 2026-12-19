"""Likelihood and checkpoint contracts for recurrent wrist exploration."""
import math

import pytest
import torch

from research.train_wrist import action_logp, collect, policy, setup, update
from research.wrist import Wrist, config


@pytest.mark.parametrize("rho", [0., .9])
def test_action_density(rho):
    torch.manual_seed(47)
    steps, worlds, joints = 7, 3, 6
    t = torch.arange(steps)
    live = (t[:, None] < torch.tensor([7, 1, 4])).flatten().nonzero().flatten()
    mean, logstd, act = torch.randn(3, steps*worlds, joints, dtype=torch.double)
    mean.requires_grad_()
    logstd.requires_grad_()
    full = action_logp(mean, logstd, act, rho, worlds)
    actual = action_logp(mean[live], logstd[live], act[live], rho, worlds, (live, len(mean)))
    torch.testing.assert_close(actual, full[live])
    # Check the density and gradients independently, including histories that
    # start or finish at different indices in the packed minibatch.
    expected = 0.
    for i in range(worlds):
        idx = live[live % worlds == i]
        dt = (t[:, None]-t).abs()[:len(idx), :len(idx)]
        scale = logstd[idx].exp().T
        cov = scale[:, :, None]*scale[:, None, :]*rho**dt.double()
        joint = torch.distributions.MultivariateNormal(mean[idx].T, covariance_matrix=cov)
        expected = expected + joint.log_prob(act[idx].T).sum() + len(idx)*joints*.5*math.log(2*math.pi)
    torch.testing.assert_close(actual.sum(), expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (mean, logstd)),
                               torch.autograd.grad(expected, (mean, logstd)))


@pytest.mark.parametrize("rho", [0., .9])
def test_spread_update(rho):
    cfg = config(["wrist.worlds=32", "wrist.bank_size=256", "wrist.horizon=8",
                  "wrist.episode_ticks=16", "wrist.ppo.batch=128", "wrist.ppo.epochs=1",
                  "wrist.alignment=true", "wrist.gru=true", "wrist.input_mode=area2",
                  "wrist.size=64", "wrist.workspace.min_pixels=16"])
    setup(cfg.wrist.seed)
    env = Wrist(cfg)
    parent = policy(env)
    cfg.wrist.ppo.adaptive_spread = True
    cfg.wrist.ppo.noise_rho = rho
    net = policy(env)
    net.initialize(parent.state_dict())
    state, _ = env.observe()
    mean, _, _, _, logstd = net(env.rgb, state)
    torch.testing.assert_close(mean, parent.mean(env.rgb, state))
    torch.testing.assert_close(logstd, parent.logstd.expand_as(mean))
    batch, _ = collect(env, net)
    images, states, _, raw, old = batch[:5]
    live = batch[-1].nonzero().flatten()
    positions = live, len(images)
    with torch.no_grad():
        mean, _, _, _, logstd = net(images[live], states[live], steps=net.sequence, positions=positions)
        new = action_logp(mean, logstd, raw[live], rho, env.n, positions)
        torch.testing.assert_close((new-old[live]).exp(), torch.ones_like(new), atol=.002, rtol=.002)
    opt = torch.optim.Adam(net.parameters(), lr=.0001)
    stats = update(net, opt, batch, cfg.wrist.ppo)
    assert torch.isfinite(stats).all()
    assert net.spread[-1].weight.abs().max() > 0
    assert net.spread[0].weight.grad.norm() > 0
    assert net(env.rgb, state)[-1].std(0).mean() > 0
