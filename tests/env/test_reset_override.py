"""Pinned arm and sponge reset states in the CPU reference."""

import numpy as np
import pytest
from hydra import compose, initialize

from src.observations.cpu_env import SO101LiftEnv, RuntimeEnvConfig, sample_cube_orientation

QPOS = np.array([0.3, -1.5, 1.57, -0.4, 1.45, -0.01])


@pytest.fixture(scope="module")
def env():
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config")
    instance = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=RuntimeEnvConfig())
    yield instance
    instance.close()


def test_reset_pins_qpos_and_cube(env):
    rng = np.random.default_rng(0)
    cube_quat, rest_half_z = sample_cube_orientation(rng, env.cube_half_extents)
    cube_pos = np.array([0.2, -0.05, rest_half_z])
    env.reset(seed=0, options={"qpos": QPOS, "cube_pos": cube_pos,
                               "cube_quat": cube_quat})
    np.testing.assert_allclose(env._get_joint_pos(), QPOS, atol=1e-12)
    np.testing.assert_allclose(env._get_cube_pos(), cube_pos, atol=1e-12)
    assert env.cube_rest_half_z == rest_half_z
    # actuator/profile state must start at the pinned pose, not snap from 0
    np.testing.assert_allclose(env.data.ctrl[:6], QPOS, atol=1e-12)
    # holding still keeps the arm at the pinned pose (no reset transient)
    env.step(np.zeros(6))
    np.testing.assert_allclose(env._get_joint_pos(), QPOS, atol=0.02)


def test_partial_override_keeps_sampling(env):
    obs1, _ = env.reset(seed=3, options={"qpos": QPOS})
    np.testing.assert_allclose(env._get_joint_pos(), QPOS, atol=1e-12)
    cube1 = env._get_cube_pos()
    env.reset(seed=4, options={"qpos": QPOS})
    assert not np.allclose(env._get_cube_pos(), cube1)  # cube still sampled


def test_cube_pos_requires_quat(env):
    with pytest.raises(AssertionError):
        env.reset(seed=0, options={"cube_pos": np.array([0.2, 0.0, 0.01])})
