"""Likelihood and checkpoint contracts for recurrent wrist exploration."""
import pytest
import torch
from torchrl.modules import IndependentNormal

from src.policy.model import Policy, policy
from src.policy.settings import config
from src.sim.env import setup, LiftEnv
from src.training.ppo import PPO, action_params


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("multiplier", [1, 3, 6])
def test_initial_spread(adaptive, multiplier):
    w = config(["lift.ppo.adaptive_spread=false"]).lift
    parent = Policy(w, 24, 48)
    with torch.no_grad():
        parent.logstd.copy_(torch.linspace(.04, .09, 6).log())
    w.ppo.adaptive_spread = adaptive
    net = Policy(w, 24, 48)
    net.initialize(parent.state_dict(), spread_multiplier=multiplier)
    reloaded = Policy(w, 24, 48)
    reloaded.load_state_dict(net.state_dict())
    x = torch.rand(4, w.size, w.size, 3)
    state = torch.randn(4, 24)
    mean, _, _, _, logstd = reloaded(x, state, steps=2)
    torch.testing.assert_close(mean, parent(x, state, steps=2)[0])
    torch.testing.assert_close(logstd.exp(), multiplier*parent.logstd.exp().expand_as(mean))
    with pytest.raises(ValueError, match="multiplier"):
        net.initialize(parent.state_dict(), spread_multiplier=0)


@pytest.mark.parametrize("rho", [0., .9])
def test_action_density(rho):
    torch.manual_seed(47)
    steps, worlds, joints = 7, 3, 6
    t = torch.arange(steps)
    live = (t[:, None] < torch.tensor([7, 1, 4])).flatten().nonzero().flatten()
    mean, logstd, act = torch.randn(3, steps*worlds, joints, dtype=torch.double)
    mean.requires_grad_()
    logstd.requires_grad_()
    full = IndependentNormal(*action_params(mean, logstd, act, rho, worlds)).log_prob(act)
    params = action_params(mean[live], logstd[live], act[live], rho, worlds, (live, len(mean)))
    actual = IndependentNormal(*params).log_prob(act[live])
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
        expected = expected + joint.log_prob(act[idx].T).sum()
    torch.testing.assert_close(actual.sum(), expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (mean, logstd)),
                               torch.autograd.grad(expected, (mean, logstd)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")
@pytest.mark.parametrize("rho", [0., .9])
def test_spread_update(rho):
    cfg = config(["lift.worlds=32", "lift.bank_size=256", "lift.horizon=8",
                  "lift.episode_ticks=16", "lift.ppo.batch=128", "lift.ppo.epochs=1",
                  "lift.ppo.adaptive_spread=false"])
    setup(cfg.lift.seed)
    env = LiftEnv(cfg)
    parent = policy(env)
    cfg.lift.ppo.adaptive_spread = True
    cfg.lift.ppo.noise_rho = rho
    net = policy(env)
    net.initialize(parent.state_dict())
    state, _ = env.observe()
    mean, _, _, _, logstd = net(env.rgb, state)
    torch.testing.assert_close(mean, parent.mean(env.rgb, state))
    torch.testing.assert_close(logstd, parent.logstd.expand_as(mean))
    learner = PPO(net, cfg.lift.ppo)
    batch, _ = learner.collect(env)
    images, states = batch["rgb"], batch["state"]
    raw, old = batch["action"], batch["action_log_prob"]
    live = batch["valid"].nonzero().flatten()
    positions = live, len(images)
    with torch.no_grad():
        mean, _, _, _, logstd = net.forward_prepared(
            images[live], states[live], steps=net.sequence, positions=positions)[:5]
        params = action_params(mean, logstd, raw[live], rho, env.n, positions)
        new = IndependentNormal(*params).log_prob(raw[live])
        torch.testing.assert_close((new-old[live]).exp(), torch.ones_like(new), atol=.002, rtol=.002)
    opt = torch.optim.Adam(net.parameters(), lr=.0001)
    stats = learner.update(opt, batch)
    assert all(x.isfinite() for x in stats.values())
    assert net.spread.weight.abs().max() > 0
    assert net.spread.weight.grad.norm() > 0
    assert net(env.rgb, state)[-1].std(0).mean() > 0
