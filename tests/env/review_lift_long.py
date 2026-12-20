"""Independent hold and recurrent padding checks."""
import pytest
import torch

from src.train import Segmentation, policy, setup
from src.lift_env import LiftEnv, config, hold_progress
from src.ppo import PPO, targets


def test_hold_progress():
    high = torch.rand(100, 64) > .05
    high[:62, 0] = True
    high[62:, 0] = False
    high[59, 1] = False
    high[:59, 1] = True
    streak = torch.zeros(64, dtype=torch.int)
    success = streak.bool()
    for i, block in enumerate(high.split(10)):
        streak, won = hold_progress(streak, block, 60)
        success |= won
        history = high[:(i+1)*10]
        expected = history.flip(0).cumprod(0).sum(0)
        assert torch.equal(streak, expected)
        if len(history) >= 60:
            assert torch.equal(success, history.unfold(0, 60, 1).all(-1).any(0))
    assert success[0] and not success[1]


class AlternatingHolds(LiftEnv):
    """Even worlds reach the target immediately, odd worlds never reach it."""
    def substeps(self):
        hits, grip, high = super().substeps()
        high[:, ::2] = True
        high[:, 1::2] = False
        return hits, grip, high


@pytest.fixture
def long_cfg():
    cfg = config(["lift.worlds=32", "lift.bank_size=256", "lift.horizon=8",
                  "lift.episode_ticks=16", "lift.ppo.batch=128", "lift.ppo.epochs=1",
                  "lift.dr.scale=1", "lift.latency.enabled=true", "lift.alignment=true",
                  "lift.hiwonder.enabled=true", "lift.hiwonder.samples=1", "lift.size=64",
                  "lift.workspace.min_pixels=16", "lift.input_mode=area2", "lift.gru=true"])
    setup(cfg.lift.seed)
    return cfg


def test_padding_and_recurrent_update(long_cfg):
    env = AlternatingHolds(long_cfg)
    env.reset()
    net = policy(env)
    torch.nn.init.normal_(net.readout.weight, std=.1)
    decoder = Segmentation(net).cuda()
    p = env.w.ppo
    learner = PPO(net, p)
    batch, metrics = learner.collect(env)
    assert metrics["active_steps"] == batch["valid"].sum()
    assert net.sequence == env.tick == 16
    valid = batch["valid"].view(16, 32)
    cutoff = env.w.hold_ticks
    assert valid[:cutoff].all() and valid[:, 1::2].all()
    assert not valid[cutoff:, ::2].any()
    assert metrics["success"] == metrics["short"] == .5
    assert (env.actions[::2] == 0).all()
    live = valid.flatten().nonzero().flatten()
    rgb, state = batch["rgb"], batch["state"]
    with torch.no_grad():
        full = net(rgb, state, steps=16)[0]
        compact = net(rgb[live], state[live], steps=16, positions=(live, len(rgb)))[0]
        torch.testing.assert_close(compact, full[live], atol=.0002, rtol=.002)
    rew, val = torch.randn_like(valid.float()), torch.randn_like(valid.float())
    rew[~valid] = val[~valid] = torch.nan
    ret, adv = targets(rew, val, valid, p)
    torch.testing.assert_close(ret[cutoff-1, ::2], rew[cutoff-1, ::2])
    torch.testing.assert_close(adv[valid].mean(), torch.tensor(0., device=adv.device))
    assert torch.isfinite(adv).all()
    for x in batch.exclude("valid").values():
        x[~valid.flatten()] = torch.nan
    opt = torch.optim.Adam([*net.parameters(), *decoder.parameters()], lr=.0001)
    stats = learner.update(opt, batch, decoder, .12)
    assert all(x.isfinite() for x in stats.values()) and stats["segmentation_loss"] > 0
    assert net.gru.weight_hh_l0.grad.norm() > 0
