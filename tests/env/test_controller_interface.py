"""Controller-state observability and command-relative policy contracts."""

import numpy as np
import pytest
from hydra import compose, initialize

from src.observations.cpu_env import SO101LiftEnv, runtime_cfg_from_hydra
from src.control.controller_state import CONTROLLER_OBS_DIM


def config():
    with initialize(config_path="../../conf", version_base=None):
        return compose(config_name="config", overrides=[
            "dr=none", "marker_always_visible=true",
        ])


@pytest.mark.parametrize("history_taps", [(0,), (0, 2, 5)])
def test_controller_block_is_current_only(history_taps):
    cfg = config()
    cfg.history_taps = list(history_taps)
    env = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg))
    split = env.obs_dim - CONTROLLER_OBS_DIM
    try:
        obs, _ = env.reset(seed=81)
        for step in range(12):
            assert obs.shape == env.observation_space.shape
            qpos = env._get_joint_pos()
            expected = np.concatenate([
                env._ctrl_target - qpos, env._servo_profile.pos - qpos,
                env._servo_profile.vel,
            ]).astype(np.float32)
            np.testing.assert_array_equal(obs[split:env.obs_dim], expected)
            obs, _, _, _, _ = env.step(np.full(6, .6 if step < 5 else -.3))
    finally:
        env.close()


def test_controller_state_uses_observed_encoder_and_distinguishes_hidden_profile():
    cfg = config()
    env = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg))
    try:
        env.reset(seed=81)
        env._qpos_bias[:] = .02
        env._serve_obs(reset=True)
        obs = env._serve_obs(reset=True)
        split = env.obs_dim - CONTROLLER_OBS_DIM
        observed = obs[:env.n_joints]
        np.testing.assert_allclose(obs[split:split + 6], env._ctrl_target - observed, atol=1e-7)
        assert np.max(np.abs(observed - env._get_joint_pos())) > .019
        before = env.data.qpos.copy()
        env._servo_profile.pos[0] += .01
        env._servo_profile.vel[0] += .2
        changed = env._serve_obs(reset=True)
        np.testing.assert_array_equal(changed[:split], obs[:split])
        assert changed[split + 6] != obs[split + 6]
        assert changed[split + 12] != obs[split + 12]
        np.testing.assert_array_equal(env.data.qpos, before)
    finally:
        env.close()
