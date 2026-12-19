"""Mounted Warp checks with a fit selected by DRIVE_FIT. No training."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from research.wrist import Wrist, config
from src.servo_profile import ServoProfile


def test_fitted_wrist():
    path = Path(os.environ["DRIVE_FIT"])
    fit = json.loads(path.read_text())
    cfg = config([f"wrist.drive_fit={path}", "wrist.worlds=8"])
    env = Wrist(cfg, evaluation=True)
    assert env.dynamics is None
    env.reset()
    mount = cfg.wrist.mount
    assert env.model.body("wrist_payload").mass[0] == pytest.approx(
        mount.bracket_kg + mount.board_kg + mount.lens_kg)
    np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], fit["params"]["kp"])
    settings = fit["servo_settings"]
    reference = ServoProfile(env.model.nu, settings["speed"], settings["accel"])
    assert env.drive.profile.a_max == reference.a_max
    assert env.drive.profile.v_max == reference.v_max
    env.step(torch.full_like(env.actions, 0.25))
    assert torch.isfinite(env.q).all()


def test_episode_dynamics():
    import mujoco
    import warp as wp

    path = Path(os.environ["DRIVE_FIT"])
    cfg = config([f"wrist.drive_fit={path}", "wrist.worlds=16", "wrist.dynamics.scale=1"])
    env = Wrist(cfg, evaluation=True)
    dr = env.dynamics
    widths = cfg.wrist.dynamics
    env.reset()
    gains = dr.gain[:, :, 0].clone()
    mass = dr.mass.clone()
    assert gains.std(0).min() > 0 and mass.std() > 0
    assert (gains/dr.kp - 1).abs().max() <= widths.stiffness
    assert (mass/dr.nominal_mass - 1).abs().max() <= widths.payload
    assert (dr.friction[:, env.dof]/dr.nominal_friction[env.dof] - 1).abs().max() <= widths.friction
    torch.testing.assert_close(-dr.bias[:, :, 1], gains)
    torch.testing.assert_close(-dr.bias[:, :, 2]/dr.kv, dr.damping[:, env.dof]/dr.nominal_damping[env.dof])
    torch.testing.assert_close(dr.inertia, dr.nominal_inertia * (mass/dr.nominal_mass)[:, None])
    torch.testing.assert_close(wp.to_torch(env.drive.m.body_mass)[:, dr.payload],
                               dr.nominal_mass.expand(env.n))
    # Compare cached inertia terms to the same payload in CPU MuJoCo.
    cpu = copy.copy(env.model)
    cpu.body_mass[dr.payload] = mass[0].item()
    cpu.body_inertia[dr.payload] = dr.inertia[0].cpu().numpy()
    mujoco.mj_setConst(cpu, mujoco.MjData(cpu))
    np.testing.assert_allclose(env.m.body_subtreemass.numpy()[0], cpu.body_subtreemass, atol=1e-6)
    np.testing.assert_allclose(env.m.dof_invweight0.numpy()[0], cpu.dof_invweight0, rtol=2e-4)
    for _ in range(3):
        env.step(torch.full_like(env.actions, .25))
    assert torch.isfinite(env.q).all()
    torch.testing.assert_close(dr.gain[:, :, 0], gains)
    torch.testing.assert_close(dr.mass, mass)
    env.reset()
    assert not torch.equal(dr.gain[:, :, 0], gains)
    assert not torch.equal(dr.mass, mass)
    env.randomization = 0.
    env.reset()
    torch.testing.assert_close(dr.gain[:, :, 0], dr.kp.expand_as(gains))
    torch.testing.assert_close(dr.mass, dr.nominal_mass.expand_as(mass))
    torch.testing.assert_close(dr.damping, dr.nominal_damping.expand_as(dr.damping))
    torch.testing.assert_close(dr.friction, dr.nominal_friction.expand_as(dr.friction))


def test_dynamics_change_physics_without_changing_controller():
    path = Path(os.environ["DRIVE_FIT"])
    cfg = config([f"wrist.drive_fit={path}", "wrist.worlds=16",
                  "wrist.bank_size=256", "wrist.dynamics.scale=1", "wrist.latency.enabled=false",
                  "wrist.dr.scale=0"])
    env = Wrist(copy.deepcopy(cfg))
    states = []
    for level in (0., .5, 1., 1.):
        env.randomization = level
        # Repeat the same placement and draw at each randomization strength.
        torch.manual_seed(cfg.wrist.eval_seed)
        env.dynamics.seed(cfg.wrist.eval_seed)
        env.reset()
        start = env.q.clone()
        env.step(torch.full_like(env.actions, .75))
        states.append((start, env.target.clone(), env.q.clone(), env.dynamics.mass.clone()))
    for start, target, _, _ in states[1:]:
        torch.testing.assert_close(start, states[0][0])
        torch.testing.assert_close(target, states[0][1])
    assert (states[0][2] - states[2][2]).abs().max() > 1e-4
    torch.testing.assert_close(states[1][3], (states[0][3]+states[2][3])/2)
    torch.testing.assert_close(states[2][3], states[3][3])
