"""Measure loaded tracking, grip torque and reversals with the calibrated drive.

Run python -m scripts.profile_stall for CPU-only diagnostics.
"""

import os

import mujoco
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from real.twin.constants import POLICY_HZ
from src.base_env import JOINT_NAMES, RuntimeEnvConfig
from src.bps_lift_env import SO101LiftEnv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIFT_IDX = JOINT_NAMES.index("shoulder_lift")
ELBOW_IDX = JOINT_NAMES.index("elbow_flex")
GRIP_IDX = JOINT_NAMES.index("gripper")


def _make_env(action_scale=None):
    with initialize_config_dir(config_dir=os.path.join(REPO_ROOT, "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "shaping=none"])
    env_cfg = OmegaConf.to_container(cfg.lift_env, resolve=True)
    if action_scale is not None:
        env_cfg["action_scale"] = action_scale
    return SO101LiftEnv(env_cfg=env_cfg,
                        xml_path=os.path.join(REPO_ROOT, "so101/scene_lift.xml"),
                        cfg=RuntimeEnvConfig())


def _drive(env, action, n_ticks):
    """Step a constant action, returning per-tick (qpos, profile_setpoint)."""
    qpos_log, set_log = [], []
    for _ in range(n_ticks):
        env.step(action.astype(np.float32))
        qpos_log.append(env.data.qpos[env.joint_qposadr].copy())
        set_log.append(env._servo_profile.pos.copy())
    return np.array(qpos_log), np.array(set_log)


def show_profile_divergence_under_gravity_load():
    """Compare the profiled setpoint with the measured joints during a lift."""
    env = _make_env()
    env.reset(seed=0)
    qpos, setp = _drive(env, _lift_action(+1.0), 60)
    lag = setp - qpos  # setpoint ahead of measured => positive when loaded

    print("\n--- profile divergence under load (shoulder_lift) ---")
    print(f"steady setpoint-qpos lag (rad): lift={lag[-1, LIFT_IDX]:+.4f}  "
          f"elbow={lag[-1, ELBOW_IDX]:+.4f}")
    print(f"shoulder_lift qpos travel     : {qpos[-1, LIFT_IDX] - qpos[0, LIFT_IDX]:+.4f} rad "
          f"over {len(qpos)} ticks")
    print(f"elbow_flex   qpos travel      : {qpos[-1, ELBOW_IDX] - qpos[0, ELBOW_IDX]:+.4f} rad")


def show_achieved_vs_commanded_speed():
    """Quantify authority loss: steady per-tick joint motion vs the commanded
    action_scale, free of cube contact (gripper open, arm sweeping a joint)."""
    env = _make_env()
    env.reset(seed=1)
    scale = env.action_scale

    # Drive shoulder_pan (gravity-unloaded about vertical axis) to isolate the
    # accel ramp from gravity lag.
    action = np.zeros(env.n_joints)
    action[JOINT_NAMES.index("shoulder_pan")] = 1.0
    qpos, _ = _drive(env, action, 40)
    per_tick = np.diff(qpos[:, JOINT_NAMES.index("shoulder_pan")])

    print("\n--- achieved vs commanded per-tick motion (unloaded pan) ---")
    print(f"commanded action_scale (rad/tick): {scale:.4f}")
    print(f"steady achieved (rad/tick)       : {per_tick[-5:].mean():.4f}")
    print(f"fraction of commanded            : {per_tick[-5:].mean() / scale:.2%}")
    print(f"ticks to reach 90% of steady     : "
          f"{_ticks_to_frac(per_tick, 0.9)}")


def show_gripper_holding_force():
    """Is grip the bottleneck rather than accel? Close the gripper hard and
    report the actuator torque it can hold vs the cube weight it must support."""
    env = _make_env()
    env.reset(seed=2)

    action = np.zeros(env.n_joints)
    action[GRIP_IDX] = -1.0  # close (sign checked below via travel direction)
    qpos, setp = _drive(env, action, 60)

    kp = env.model.actuator_gainprm[GRIP_IDX, 0]  # position actuator P gain
    steady_err = abs(setp[-1, GRIP_IDX] - qpos[-1, GRIP_IDX])
    hold_torque = abs(env.data.actuator_force[GRIP_IDX])

    cube_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cube_mass = env.model.body_mass[cube_id]
    cube_weight = cube_mass * abs(env.model.opt.gravity[2])

    print("\n--- gripper holding capacity ---")
    print(f"gripper kp                    : {kp:.2f}")
    print(f"steady setpoint-qpos err (rad): {steady_err:.4f}")
    print(f"actual joint torque (N·m): {hold_torque:.4f}")
    print(f"cube mass / weight            : {cube_mass*1e3:.1f} g / {cube_weight:.4f} N")
    print(f"gripper travel (close)        : {qpos[-1, GRIP_IDX] - qpos[0, GRIP_IDX]:+.4f} rad")


def show_action_scale_sweep():
    """What does raising action_scale buy? Sweep it through the loaded-lift and
    unloaded-pan drives and report margin (scale - lag), authority %, and the
    real-arm peak-speed ceiling it implies (action_scale * control_hz)."""
    pan = JOINT_NAMES.index("shoulder_pan")
    print("\n--- action_scale sweep ---")
    print(f"{'scale':>6} {'lift_lag':>9} {'margin':>8} {'pan %cmd':>9} "
          f"{'lift travel':>12} {'real v_max(rad/s)':>17}")
    for scale in (0.07, 0.10, 0.14, 0.20):
        env = _make_env(action_scale=scale); env.reset(seed=0)
        ql, sl = _drive(env, _lift_action(+1.0), 60)
        lag = (sl - ql)[-1, LIFT_IDX]

        env = _make_env(action_scale=scale); env.reset(seed=1)
        qp, _ = _drive(env, _pan_action(), 40)
        pan_pct = np.diff(qp[:, pan])[-5:].mean() / scale

        lift_travel = ql[-1, LIFT_IDX] - ql[0, LIFT_IDX]
        print(f"{scale:>6.2f} {lag:>+9.4f} {scale-lag:>+8.4f} {pan_pct:>8.1%} "
              f"{lift_travel:>+12.3f} {scale*POLICY_HZ:>17.2f}")


def _pan_action():
    action = np.zeros(len(JOINT_NAMES))
    action[JOINT_NAMES.index("shoulder_pan")] = 1.0
    return action


def show_transient_overshoot_and_reversal():
    """Measure stop and reversal after 20 ticks of positive pan motion."""
    pan = JOINT_NAMES.index("shoulder_pan")
    for label, direction in (("hold", 0.), ("reverse", -1.)):
        env = _make_env()
        env.reset(seed=0)
        forward, _ = _drive(env, _pan_action(), 20)
        after, _ = _drive(env, direction * _pan_action(), 25)
        drift = after[:, pan] - forward[-1, pan]
        print(f"{label}: peak tick={np.argmax(drift)+1} overshoot={drift.max():+.4f} "
              f"final displacement={drift[-1]:+.4f}")


def _lift_action(sign):
    action = np.zeros(len(JOINT_NAMES))
    action[LIFT_IDX] = sign
    action[ELBOW_IDX] = sign
    return action


def _ticks_to_frac(per_tick, frac):
    steady = per_tick[-5:].mean()
    for i, v in enumerate(per_tick):
        if v >= frac * steady:
            return i + 1
    return len(per_tick)


if __name__ == "__main__":
    show_profile_divergence_under_gravity_load()
    show_achieved_vs_commanded_speed()
    show_gripper_holding_force()
    show_action_scale_sweep()
    show_transient_overshoot_and_reversal()
