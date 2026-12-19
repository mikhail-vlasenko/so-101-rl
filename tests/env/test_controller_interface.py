"""Controller-state observability and command-relative policy contracts."""

import numpy as np
import pytest
from hydra import compose, initialize
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.base_env import obs_dim_for
from src.controller_state import CONTROLLER_OBS_DIM
from src.bps_lift_env import SO101LiftEnv
from src.networks import TakeFirst
from src.bps_train import actor_obs_dim_for, build_fresh_model, obs_norm_for, runtime_cfg_from_hydra


def config():
    with initialize(config_path="../../conf", version_base=None):
        return compose(config_name="config", overrides=[
            "env=lift", "dr=none", "shaping=none", "wandb.enabled=false",
            "marker_always_visible=true", "train.n_envs=1", "ppo.n_steps=8",
            "train.batch_size=8", "ppo.n_epochs=1", "train.net_arch=[16,16]",
        ])


@pytest.mark.parametrize("history_taps", [(0,), (0, 2, 5)])
def test_controller_block_is_current_only_and_uses_matching_normalization(history_taps):
    cfg = config()
    cfg.history_taps = list(history_taps)
    env = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg))
    center, scale = np.array(obs_norm_for(cfg, 10))
    split = env.obs_dim - CONTROLLER_OBS_DIM
    np.testing.assert_array_equal(center[split:env.obs_dim], 0)
    np.testing.assert_allclose(scale[split:split + 12], cfg.action_scale)
    np.testing.assert_allclose(scale[split + 12:env.obs_dim], scale[6:12])
    try:
        obs, _ = env.reset(seed=81)
        for step in range(12):
            assert obs.shape == center.shape
            qpos, _ = env._last_encoder_obs
            expected = np.concatenate([
                env._ctrl_target - qpos, env._servo_profile.pos - qpos,
                env._servo_profile.vel,
            ]).astype(np.float32)
            np.testing.assert_array_equal(obs[split:env.obs_dim], expected)
            teacher = env.privileged_obs()
            np.testing.assert_array_equal(teacher[-env.priv_dim - CONTROLLER_OBS_DIM:
                                                   -env.priv_dim], expected)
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
        observed, _ = env._last_encoder_obs
        np.testing.assert_allclose(obs[split:split + 6], env._ctrl_target - observed)
        assert np.max(np.abs(observed - env._get_joint_pos())) > .019
        before = env.data.qpos.copy()
        env._servo_profile.pos[0] += .01
        env._servo_profile.vel[0] += .2
        changed = env._serve_obs(reset=True)
        np.testing.assert_array_equal(changed[:split], obs[:split])
        np.testing.assert_array_equal(changed[-env.priv_dim:], obs[-env.priv_dim:])
        assert changed[split + 6] != obs[split + 6]
        assert changed[split + 12] != obs[split + 12]
        np.testing.assert_array_equal(env.data.qpos, before)
    finally:
        env.close()


def test_controller_interface_trains_and_roundtrips(tmp_path):
    cfg = config()
    venv = DummyVecEnv([lambda: SO101LiftEnv(
        env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg))])
    try:
        model = build_fresh_model(cfg, venv, obs_norm_for(cfg, 10), [16, 16], 12,
                                  actor_obs_dim=actor_obs_dim_for(cfg), verbose=0)
        model.learn(16)
        path = tmp_path / "controller.zip"
        model.save(path)
        loaded = PPO.load(path, env=venv)
        assert loaded.observation_space.shape == (163,)
        assert actor_obs_dim_for(cfg) == obs_dim_for(1) == 124
        assert isinstance(loaded.policy.mlp_extractor.policy_net[0], TakeFirst)
    finally:
        venv.close()


def test_reach_observation_matches_real_builder():
    import mujoco

    from real.rollout.rollout_real import build_obs
    from src.reach_env import SO101ReachEnv

    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=reach"])
    env = SO101ReachEnv(env_cfg=cfg.reach_env, cfg=runtime_cfg_from_hydra(cfg))
    try:
        obs, _ = env.reset(seed=81)
        qpos = env._get_joint_pos()
        qvel = env.data.qvel[env.joint_dofadr].copy()
        real = build_obs(env.model, mujoco.MjData(env.model), env.joint_qposadr,
                         env.ee_site_id, qpos, qvel, env.waypoint_idx,
                         env.n_waypoints, env._prev_actions, env._controller_obs(qpos))
        np.testing.assert_array_equal(obs, real)
        center, _ = obs_norm_for(cfg, env.n_substeps)
        assert obs.shape == (len(center),)
    finally:
        env.close()
