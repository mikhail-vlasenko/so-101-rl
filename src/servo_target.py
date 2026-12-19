"""One policy tick for CPU MuJoCo and real ArmLoop rollouts.

The command state advances from the last limited raw command, even when the
physical arm stalls. Simulation starts from an encoded pose. Hardware starts
from the actual bus reading. Both use the same calibration, action precision,
history and estimate of the firmware profile in policy time.

The physics loop consumes the estimated setpoints. The serial loop streams
raw targets and lets the firmware generate the physical setpoints. Warp
runs equivalent batched kernels on device (src/warp_drive.py).
"""

import mujoco
import numpy as np

from real.calib.calibration import load_calibration, load_compliance
from real.calib.compliance import encoder_raw_to_true, true_to_encoder_raw
from real.twin.control import clamp_raw_delta
from real.twin.mapping import FOLLOWER_CALIBRATION_PATH, JointMaps, load_joint_maps
from src.servo_profile import ServoProfile
from src.units import action_to_target, max_raw_delta_per_step


class ServoTargetLimiter:
    def __init__(self, model: mujoco.MjModel, action_scale: float, *,
                 jm: JointMaps | None = None, qpos_bias: np.ndarray | None = None,
                 compliance: np.ndarray | None = None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.jm = load_joint_maps(model, FOLLOWER_CALIBRATION_PATH) if jm is None else jm
        self.low, self.high = self.jm.xml_low(), self.jm.xml_high()
        self.direction = np.ones(len(self.jm.items), dtype=np.int8)
        self.qpos_bias = load_calibration() if qpos_bias is None else np.asarray(qpos_bias, dtype=np.float64)
        self.compliance = load_compliance() if compliance is None else np.asarray(compliance, dtype=np.float64)
        if self.qpos_bias.shape != self.low.shape or self.compliance.shape != self.low.shape:
            raise ValueError(f"Expected bias and compliance of shape {self.low.shape}")
        self.action_scale = action_scale
        self.max_raw_delta = max_raw_delta_per_step(action_scale)
        self.previous_raw = None

    def encode(self, target):
        return true_to_encoder_raw(
            self.model, self.data, self.jm, self.direction, target,
            self.qpos_bias, self.compliance)

    def decode(self, raw):
        return encoder_raw_to_true(
            self.model, self.data, self.jm, self.direction, raw,
            self.qpos_bias, self.compliance)

    def reset(self, qpos):
        self.previous_raw = self.encode(qpos)

    def _limited_raw(self, previous_raw, target):
        return clamp_raw_delta(previous_raw, self.encode(target), self.max_raw_delta)

    def limit(self, target):
        assert self.previous_raw is not None, "reset the target limiter before stepping"
        self.previous_raw = self._limited_raw(self.previous_raw, target)
        return self.decode(self.previous_raw)

    def _request(self, reference, action):
        # Match the trained policy and Warp. Widening before quantization can
        # change rounding at a half-count and shift all subsequent commands.
        action = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)
        return action, action_to_target(reference, action, self.action_scale, self.low, self.high)

    def scripted_target(self, previous_raw, desired_raw):
        """Plan a bounded waypoint without advancing policy state."""
        reference = self.decode(previous_raw)
        action = (self.decode(desired_raw) - reference) / self.action_scale
        _, target = self._request(reference, action)
        return self._limited_raw(previous_raw, target)

    def policy_tick(self, reference: np.ndarray, action: np.ndarray, history: np.ndarray,
                    profile: ServoProfile | None, n_substeps: int):
        """Apply one action and return the applied action, target and setpoints."""
        action, requested = self._request(reference, action)
        target = self.limit(requested)
        if len(history):
            history[:-1] = history[1:]
            history[-1] = action

        setpoints = (profile.tick(reference, target, n_substeps, self.model.opt.timestep)
                     if profile is not None else np.broadcast_to(target, (n_substeps, len(target))))
        return action, target, setpoints
