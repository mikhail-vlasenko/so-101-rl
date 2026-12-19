"""Opt-in GPU tests for the standalone wrist experiment."""
import numpy as np
import pytest
import torch
import warp as wp

from research.eval_wrist import compare, sustained
from research.train_wrist import collect, policy, setup, update
from research.wrist import Wrist, config, grasped
from src.servo_profile import ServoProfile
from src.units import action_to_target


@pytest.fixture(scope="module")
def cfg():
    return config(["wrist.worlds=64", "wrist.ppo.batch=512"])


@pytest.fixture(scope="module")
def env(cfg):
    setup(cfg.wrist.seed)
    return Wrist(cfg, evaluation=True)


def test_loaded_faces_and_retention():
    loads = torch.zeros(4, 2, 6)
    loads[:, 0, 0] = 1
    loads[[0, 3], 1, 1] = 1
    loads[1, 1, 2] = 1
    assert grasped(loads, torch.tensor([0., 0., 0., 1.])).tolist() == [True, False, False, False]
    contact = torch.ones(119, 2, dtype=torch.bool)
    contact[59, 0] = False
    assert sustained(contact, 60).any(0).tolist() == [False, True]


def test_pairs_exclude_contacts_and_measure_direction():
    common = dict(initial=np.zeros((3, 5)), sign=np.array([-1, 1, 1]),
                  valid=np.ones(3, bool), success=np.zeros(3, bool), obs=np.zeros((2, 3, 6)))
    shifted = dict(common, valid=np.array([True, True, False]), success=np.array([True, False, True]),
                   obs=common["obs"].copy())
    shifted["obs"][1, :, 3] = [-0.01, 0.01, -1]
    result, eligible = compare(dict(live=common, frozen=common, shift_live=shifted, shift_frozen=common))
    assert eligible.tolist() == [True, True, False]
    assert result["advantage"] == 0.5
    assert result["correction_mm"] == [0, 10]


def test_wrist_observation(env):
    env.reset()
    np.testing.assert_array_equal(env.rc.cam_id_map.numpy(), [env.model.camera("wrist").id])
    assert env.model.camera("wrist").bodyid[0] == env.model.body("gripper").id
    assert env.rgb.shape == (env.n, env.w.size, env.w.size, 3)
    assert 0 <= env.rgb.min() and env.rgb.max() <= 1
    assert (env.ee[:, 2] > 2*env.base_z).all()
    assert env.xyz[:, 0].std() > 0
    assert env.ee[:, 1].std() > 0
    state, critic = env.observe()
    assert state.shape == (env.n, 24)
    assert not env.actions.any()
    before = env.rgb.clone()
    env.xyz[:, 0] += env.w.shift_m
    env.render()
    after, extra = env.observe()
    assert torch.equal(state, after)
    assert not torch.equal(critic, extra)
    assert ((env.rgb-before).abs().sum(dim=(1, 2, 3)) > 1).all()
    env.reset()
    assert not env.success.any()
    assert not env.v.any()


def test_live_drive(env):
    env.reset()
    lim = env.drive.limiter
    pos = env.q[0, env.joints].cpu().double().numpy()
    lim.reset(pos)
    profile = ServoProfile(env.model.nu)
    profile.reset(pos)
    rng = np.random.default_rng(515)
    for _ in range(12):
        actions = rng.uniform(-1, 1, (env.n, env.model.nu)).astype(np.float32)
        goal = action_to_target(pos, actions[0], env.drive.scale, lim.jm.xml_low(), lim.jm.xml_high())
        target = lim.limit(goal)
        ctrl = profile.tick(pos, target, env.steps, env.model.opt.timestep)
        pos = target
        env.step(torch.as_tensor(actions, device="cuda"))
        np.testing.assert_array_equal(env.drive.raw.numpy()[0], lim.previous_raw)
        np.testing.assert_allclose(env.drive.out.numpy()[:, 0], ctrl, atol=1e-6)
        _, grip, high = env.substeps()
        assert high.shape == (env.steps, env.n)
        assert not (high & ~grip).any()
    env.check()
    env.reset()
    assert not wp.to_torch(env.drive.vel).any()


def test_one_update(cfg):
    sim = Wrist(cfg)
    sim.reset()
    net = policy(sim)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.wrist.ppo.lr)
    before = net.image[0].weight.detach().clone()
    batch, metrics = collect(sim, net)
    stats = update(net, opt, batch, cfg.wrist.ppo)
    assert torch.isfinite(metrics).all() and torch.isfinite(stats).all()
    assert not torch.equal(before, net.image[0].weight)
