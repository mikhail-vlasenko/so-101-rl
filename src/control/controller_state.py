"""Command-derived controller features shared by simulation and real rollout.

The profile position/velocity are an open-loop estimate from the issued command
stream, not a measurement of firmware internals. Offsets use the same observed
encoder sample as the rest of the actor input, including its noise and bias.
The current 18-value block follows BPS, outside observation history.
"""

import numpy as np

from src.control.robot_spec import JOINT_NAMES

CONTROLLER_OBS_DIM = 3 * len(JOINT_NAMES)


def controller_state(qpos, target, profile_pos, profile_vel):
    return np.concatenate([
        target - qpos, profile_pos - qpos, profile_vel,
    ]).astype(np.float32)
