"""Ten-second training and paired recovery audits on the GPU."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.eval import rollout, saved_config
from src.train import Segmentation, imitate_reopening, policy, setup
from src.lift_env import LiftEnv, config, hold_progress
from src.ppo import PPO, targets


@pytest.mark.skipif("WRIST_LONG" not in os.environ, reason="requires trained checkpoints")
@torch.no_grad()
def test_recovery_audit():
    run = Path(os.environ["WRIST_LONG"])
    cfg = saved_config(run)
    w = cfg.lift
    seed = int(os.environ["WRIST_LONG_SEED"])
    assert seed not in (w.seed, w.eval_seed)
    w.eval_seed = seed
    w.worlds = 1024
    setup(seed)
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    tick = env.steps*env.model.opt.timestep
    dest = run/f"retry_{seed}"
    dest.mkdir(exist_ok=True)
    reference = None
    for checkpoint in os.environ["WRIST_LONG_WEIGHTS"].split(","):
        net.load_state_dict(torch.load(run/(checkpoint+".pt"), weights_only=True))
        probes = ["policy", "recovery"]
        if w.gru and w.reopen_batches and checkpoint == "final":
            probes.append("reset")
        for mode in probes:
            lift = "policy" if mode == "reset" else mode
            x = rollout(env, net, "live", False, lift=lift, reset_memory=mode == "reset")
            if reference is None:
                reference = x["initial"], x["half"]
            np.testing.assert_array_equal(x["initial"], reference[0])
            np.testing.assert_array_equal(x["half"], reference[1])
            deadline = np.minimum(np.where(x["success"], x["hold_time"], np.inf), 10.)
            empty = x["empty_tick"]*tick < deadline
            retry = x["retry_tick"]*tick < deadline
            ten = x["success"] & (x["hold_time"] <= 10.)
            if w.episode_ticks is not None:
                np.testing.assert_array_equal(x["by_deadline"], ten)
            row = dict(short=x["short"], ten=ten, late=ten & ~x["short"],
                       empty=empty, retry=retry, recovered=retry & ten,
                       full=x["success"], final=x["final"], floor=x["floor"])
            tag = checkpoint+"-"+mode
            np.savez(dest/(tag+".npz"), initial=x["initial"], half=x["half"],
                     hold_time=x["hold_time"], **row)
            stats = {k: int(v.sum()) for k, v in row.items()}
            print(tag, stats, flush=True)
            (dest/(tag+".json")).write_text(json.dumps(stats, indent=2)+"\n")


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
    assert metrics[5] == batch["valid"].sum()
    assert net.sequence == env.tick == 16
    valid = batch["valid"].view(16, 32)
    cutoff = env.w.hold_ticks
    assert valid[:cutoff].all() and valid[:, 1::2].all()
    assert not valid[cutoff:, ::2].any()
    assert metrics[3] == metrics[6] == .5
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
    assert torch.isfinite(stats).all() and stats[-1] > 0
    assert net.gru.weight_hh_l0.grad.norm() > 0


def test_reopening_updates_only_memory(long_cfg, tmp_path):
    env = LiftEnv(long_cfg)
    env.reset()
    net = policy(env)
    env.w.reopen_batches = 2
    env.w.init_checkpoint = str(tmp_path/"parent.pt")
    torch.save(net.state_dict(), env.w.init_checkpoint)
    # Force demonstrations even on the short test rollout with open jaws.
    env.w.recovery.empty_rad = 2.
    imitate_reopening(env, net)
    parent = torch.load(env.w.init_checkpoint, weights_only=True)
    changed = {key for key, x in net.state_dict().items() if not torch.equal(parent[key], x)}
    assert "readout.weight" in changed and "gru.weight_hh_l0" in changed
    assert all(key.startswith(("readout.", "gru.")) for key in changed)
