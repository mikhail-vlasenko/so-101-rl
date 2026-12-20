"""Shared servo-side safety / control constants for the real-arm tools.

Imported by `digital_twin.py` (CONTROL-mode writes) and the policy rollouts.
Single source of truth for bus-level settings. Anything derived from
`action_scale` (per-tick raw-delta clamp, speed limits) lives in `src.units`
and is computed at runtime from the composed config — not hard-coded here.
"""

# Folded pose used when a real-arm rollout parks the arm. Captured from the
# torque-off arm in a mechanically supported configuration on 2026-08-16,
# through the same encoder-bias + gravity-compliance correction as ArmLoop.
# All-zero joint angles put the links straight out in front of the base, so
# they are not a safe or useful resting target.
FOLDED_REST_QPOS = (
    -0.735780,
    -0.517607,
    1.323839,
    -0.599568,
    1.365305,
    0.300000,
)

# Servo registers used to record the bare-arm fit baked into so101.xml.
# Position gains and torque limits follow JOINT_NAMES. The gripper has a lower cap.
DRIVE_SESSION = "20261219-230156-123663"
SERVO_SPEED = 1500
SERVO_ACCEL = 254
SERVO_POSITION_KP = (12, 16, 16, 16, 16, 16)
SERVO_POSITION_KD = 32
SERVO_POSITION_KI = 0
SERVO_POSITION_DEADZONE = (1, 1, 1, 1, 1, 1)
STS3215_STALL_TORQUE_NM = 2.94
SERVO_TORQUE_LIMIT = 667  # thousandths of stall torque
SERVO_TORQUE_LIMITS = (SERVO_TORQUE_LIMIT,) * 5 + (500,)

# Nominal bus schedule for normal-speed rollouts, coordinated probes and
# System ID. Keep the packet count aligned with the simulated profile.
# Explicit --slow and --interp-hz overrides still adjust the wall schedule.
POLICY_HZ = 15.0
PACKETS_PER_TICK = 10
INTERP_HZ = POLICY_HZ * PACKETS_PER_TICK
