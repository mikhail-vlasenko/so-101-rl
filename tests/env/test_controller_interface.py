"""Controller-state observability and command-relative policy contracts."""

from dataclasses import replace

import numpy as np
import pytest
from hydra import compose, initialize
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.base_env import obs_dim_for
from src.checkpoints import validate_action_reference
from src.controller_state import CONTROLLER_OBS_DIM
from src.lift_env import SO101LiftEnv
from src.networks import TakeFirst
from src.train import actor_obs_dim_for, build_fresh_model, obs_norm_for, runtime_cfg_from_hydra


def config():
    with initialize(config_path="../../conf", version_base=None):
        return compose(config_name="config", overrides=[
            "env=lift", "dr=none", "shaping=none", "wandb.enabled=false",
            "marker_always_visible=true", "train.n_envs=1", "ppo.n_steps=8",
            "train.batch_size=8", "ppo.n_epochs=1", "train.net_arch=[16,16]",
        ])


@pytest.mark.parametrize("history_taps", [(0,), (0, 2, 5)])
def test_controller_block_preserves_sensed_state_physics_and_normalization(history_taps):
    cfg = config()
    cfg.history_taps = list(history_taps)
    runtime = runtime_cfg_from_hydra(cfg)
    fixed = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime)
    legacy = SO101LiftEnv(env_cfg=cfg.lift_env,
                         cfg=replace(runtime, controller_obs=False))
    fixed_norm = np.array(obs_norm_for(cfg, 10))
    cfg.controller_obs = False
    legacy_norm = np.array(obs_norm_for(cfg, 10))
    split = legacy.obs_dim
    np.testing.assert_array_equal(fixed_norm[:, :split], legacy_norm[:, :split])
    np.testing.assert_array_equal(fixed_norm[:, split + CONTROLLER_OBS_DIM:],
                                  legacy_norm[:, split:])
    np.testing.assert_array_equal(fixed_norm[0, split:split + CONTROLLER_OBS_DIM], 0)
    np.testing.assert_allclose(fixed_norm[1, split:split + 12], cfg.action_scale)
    np.testing.assert_allclose(fixed_norm[1, split + 12:split + 18],
                               fixed_norm[1, 6:12])
    try:
        obs, _ = fixed.reset(seed=81)
        old_obs, _ = legacy.reset(seed=81)
        for step in range(12):
            np.testing.assert_array_equal(obs[:split], old_obs[:split])
            np.testing.assert_array_equal(obs[split + CONTROLLER_OBS_DIM:], old_obs[split:])
            qpos, _ = fixed._last_encoder_obs
            expected = np.concatenate([
                fixed._ctrl_target - qpos,
                fixed._servo_profile.pos - qpos,
                fixed._servo_profile.vel,
            ]).astype(np.float32)
            np.testing.assert_array_equal(obs[split:split + CONTROLLER_OBS_DIM], expected)
            teacher = fixed.privileged_obs()
            np.testing.assert_array_equal(teacher[-fixed.priv_dim - CONTROLLER_OBS_DIM:
                                                   -fixed.priv_dim], expected)
            action = np.full(6, .6 if step < 5 else -.3, dtype=np.float32)
            obs, reward, terminated, truncated, _ = fixed.step(action)
            old_obs, old_reward, old_term, old_trunc, _ = legacy.step(action)
            assert (reward, terminated, truncated) == (old_reward, old_term, old_trunc)
            np.testing.assert_array_equal(fixed.data.qpos, legacy.data.qpos)
    finally:
        fixed.close()
        legacy.close()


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


def test_new_interface_trains_roundtrips_and_rejects_changed_action_semantics(tmp_path):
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
        assert actor_obs_dim_for(cfg) == obs_dim_for(1, controller_obs=True) == 124
        assert isinstance(loaded.policy.mlp_extractor.policy_net[0], TakeFirst)
        validate_action_reference(loaded, "target")
        with pytest.raises(ValueError, match="action reference"):
            validate_action_reference(loaded, "current")
        del loaded.control_action_reference
        validate_action_reference(loaded, "current")
        with pytest.raises(ValueError, match="action reference"):
            validate_action_reference(loaded, "target")
    finally:
        venv.close()


def test_pre_controller_teacher_view_matches_original_bps_checkpoint():
    from src.base_env import legacy_tag_actor_dim_for
    from src.teacher_obs import teacher_observation, validate_teacher_obs_dim

    cfg = config()
    cfg.action_reference = "current"
    cfg.history_taps = [0, 2]
    runtime = runtime_cfg_from_hydra(cfg)
    venv = DummyVecEnv([lambda: SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime)])
    old = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=replace(
        runtime, controller_obs=False, history_taps=(0,)))
    try:
        venv.seed(81)
        obs = venv.reset()
        expected, _ = old.reset(seed=81)
        env = venv.envs[0]
        teacher_dim = old.observation_space.shape[0]
        legacy_dim = legacy_tag_actor_dim_for(1)
        validate_teacher_obs_dim("pre_controller", teacher_dim, obs.shape[1],
                                 obs_dim_for(1, controller_obs=True),
                                 env.priv_dim, legacy_dim)
        actual = teacher_observation(venv, obs, "pre_controller", env.state_dim,
                                     env.priv_dim, legacy_dim, teacher_dim)
        np.testing.assert_array_equal(actual[0], expected)
    finally:
        venv.close()
        old.close()
