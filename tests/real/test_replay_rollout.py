"""Offline FK recordings begin after the first command has already executed."""

import csv

import numpy as np
import pytest

from real.rollout.rollout_common import load_lift_config
from src.observations.cpu_env import SO101LiftEnv, RuntimeEnvConfig
from src.control.robot_spec import JOINT_NAMES
from sysid.replay_rollout import load_rollout, run_replay


def test_replay_starts_after_first_action_and_checks_spawn(tmp_path):
    env = SO101LiftEnv(env_cfg=load_lift_config(), cfg=RuntimeEnvConfig())
    try:
        seed = 2
        env.reset(seed=seed, options={"qpos": env.model.qpos0[env.joint_qposadr]})
        path = tmp_path / "lift.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([f"{field}_{name}" for field in ("action", "qpos")
                             for name in JOINT_NAMES]
                            + [f"{field}_{axis}" for field in ("ee", "cube") for axis in "xyz"])
            for index, direction in enumerate((1.0, -1.0, 0.0)):
                action = np.zeros(env.n_joints)
                action[0] = direction
                if index:
                    env.step(action)
                writer.writerow([*action, *env._get_joint_pos(), *env._get_ee_pos(),
                                 *env._get_cube_pos()])
        rec = load_rollout(path)
        replay = run_replay(env, rec, seed)
        np.testing.assert_allclose(replay["qpos"], rec["qpos"], atol=1e-10)
        np.testing.assert_allclose(replay["cube_z"], rec["cube"][:, 2], atol=1e-10)
        assert np.ptp(replay["qpos"][:, 0]) > 0.001
        with pytest.raises(ValueError, match="spawn"):
            run_replay(env, rec, seed + 1)
    finally:
        env.close()
