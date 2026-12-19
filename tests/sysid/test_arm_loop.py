"""Contract tests for the shared real-arm rollout core (real.rollout.rollout_common.ArmLoop)
against a fake bus — no hardware. The loop must shape actions exactly like
training (action_to_target quantization + deadzone), gate all writes on
execute, and report sim-time velocities regardless of --slow.
"""

import json
import time

import mujoco
import numpy as np
import pytest

from real.rollout.rollout_common import DEFAULT_CAL, REPO_ROOT, ArmLoop
from real.twin.constants import (
    INTERP_HZ,
    SERVO_POSITION_DEADZONE,
    SERVO_POSITION_KP,
    SERVO_TORQUE_LIMIT,
)
from real.twin.mapping import load_joint_maps, rad_to_raw, raw_to_rad
from src.units import (
    SERVO_ACCEL_UNIT_RAD_S2, SERVO_DEADZONE_RAW, SERVO_RAW_UNIT_RAD,
    SERVO_SPEED_UNIT_RAD_S, action_to_target,
)
from real.twin.control import clamp_raw_delta
from real.calib.calibration import load_calibration, load_compliance
from src.base_env import RuntimeEnvConfig
from src.bps_train import ENV_REGISTRY
from hydra import compose, initialize


class FakeBus:
    """Ideal servo bus: writes land instantly, reads return the last write."""

    def __init__(self, raw0: np.ndarray):
        self.raw = np.array(raw0, dtype=np.int64)
        self.writes: list[np.ndarray] = []
        self.motion_settings = []
        self.torque_on = False
        self.kp = None
        self.deadzone = None
        self.torque_limit = None

    def read_all(self) -> np.ndarray:
        return self.raw.copy()

    def write_all(self, raw: np.ndarray, speed: int, accel: int) -> None:
        self.motion_settings.append((speed, accel))
        self.writes.append(np.array(raw, dtype=np.int64))
        self.raw = np.array(raw, dtype=np.int64)

    def start_hold(self, raw, kp, deadzone, limit, speed, accel):
        self.motion_settings.append((speed, accel))
        np.testing.assert_array_equal(raw, self.raw)
        self.set_position_kp(kp)
        self.set_position_deadzone(deadzone)
        self.set_torque_limit(limit)
        self.enable_torque_all()

    def set_position_kp(self, kp) -> None:
        self.kp = tuple(kp)

    def set_position_deadzone(self, dz) -> None:
        self.deadzone = tuple(dz)

    def set_torque_limit(self, limit) -> None:
        self.torque_limit = int(limit)

    def enable_torque_all(self) -> None:
        self.torque_on = True

    def disable_torque_all(self) -> None:
        self.torque_on = False


class StalledBus(FakeBus):
    """Record commands while a load prevents the encoder position from moving."""

    def write_all(self, raw: np.ndarray, speed: int, accel: int) -> None:
        self.writes.append(np.array(raw, dtype=np.int64))


@pytest.mark.parametrize("env_name", ["lift", "pickplace", "reach"])
@pytest.mark.parametrize("use_servo_profile", [False, True])
def test_sim_targets_match_stalled_real_loop(
        env_name, use_servo_profile, monkeypatch):
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=[f"env={env_name}"])
    env_cfg = cfg[f"{env_name}_env"]
    env_cfg.use_servo_profile = use_servo_profile
    env = ENV_REGISTRY[env_name](env_cfg=env_cfg, cfg=RuntimeEnvConfig())
    jm = load_joint_maps(env.model, DEFAULT_CAL)
    bus = StalledBus(_mid_raw(jm))
    loop = _make_loop(env.model, jm, bus, qpos_bias=load_calibration(),
                      compliance=load_compliance(), action_scale=env.action_scale,
                      prev_actions_n=env.prev_actions_n)
    # Simulate a perfectly stalled joint while retaining the real command path.
    monkeypatch.setattr(mujoco, "mj_step", lambda model, data: None)
    try:
        env.reset(seed=0)
        current = loop.boot()
        env._write_arm_pose(current)
        env._reset_control(current)
        np.testing.assert_array_equal(env._target_limiter.previous_raw, bus.raw)
        for magnitude in (1.0, -1.0, -1.0, 0.0, 1.0, -1.0):
            action = np.full(env.n_joints, magnitude, dtype=np.float32)
            previous_raw = loop.prev_raw_target.copy()
            loop.tick(action)
            env._apply_action(action)
            np.testing.assert_array_equal(
                env._target_limiter.previous_raw, loop.prev_raw_target)
            np.testing.assert_array_equal(
                env._ctrl_target, loop.limiter.decode(loop.prev_raw_target))
            assert np.all(np.abs(loop.prev_raw_target - previous_raw)
                          <= loop.max_raw_delta)
            np.testing.assert_array_equal(env._prev_actions, loop.prev_actions)
            if magnitude == 0.0:
                np.testing.assert_array_equal(loop.prev_raw_target, previous_raw)
            if use_servo_profile:
                np.testing.assert_array_equal(env._servo_profile.pos, loop.profile.pos)
                np.testing.assert_array_equal(env._servo_profile.vel, loop.profile.vel)
                np.testing.assert_array_equal(env._controller_obs(current), loop.controller_obs())

        # Reset must clear limiter history even after a binding command.
        env.reset(seed=1)
        expected_raw = loop.limiter.encode(env._get_joint_pos())
        np.testing.assert_array_equal(env._target_limiter.previous_raw, expected_raw)
    finally:
        loop.end_episode()
        env.close()


def test_policy_rounding_boundaries_match_bus(monkeypatch):
    """A count lost at a quantization edge also shifts every subsequent target."""
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=reach"])
    env = ENV_REGISTRY["reach"](env_cfg=cfg.reach_env, cfg=RuntimeEnvConfig())
    jm = load_joint_maps(env.model, DEFAULT_CAL)
    bus = StalledBus(_mid_raw(jm))
    loop = _make_loop(env.model, jm, bus, qpos_bias=load_calibration(),
                      compliance=load_compliance(), action_scale=env.action_scale,
                      prev_actions_n=env.prev_actions_n)
    monkeypatch.setattr(time, "sleep", lambda dt: None)
    try:
        env.reset(seed=0)
        current = loop.boot()
        env._reset_control(current)
        edges = [SERVO_DEADZONE_RAW, *np.arange(SERVO_DEADZONE_RAW + .5,
                                                env.action_scale / SERVO_RAW_UNIT_RAD)]
        for edge in edges:
            a = np.float32(edge * SERVO_RAW_UNIT_RAD / env.action_scale)
            below, above = np.nextafter(a, np.float32(0)), np.nextafter(a, np.float32(1))
            action = np.array([a, below, above, -a, -below, -above])
            for command in (action, -action):
                applied = loop.tick(command)
                np.testing.assert_array_equal(env._apply_action(command), applied)
                np.testing.assert_array_equal(env._target_limiter.previous_raw, bus.writes[-1],
                                              err_msg=f"raw edge {edge}")
                np.testing.assert_array_equal(env._ctrl_target, loop.ctrl_target)
                np.testing.assert_array_equal(env._servo_profile.pos, loop.profile.pos)
                np.testing.assert_array_equal(env._servo_profile.vel, loop.profile.vel)
    finally:
        loop.end_episode()
        env.close()


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(REPO_ROOT / "so101" / "scene.xml"))


@pytest.fixture(scope="module")
def jm(model):
    return load_joint_maps(model, DEFAULT_CAL)


def _mid_raw(jm):
    """Raw reading for the center of each joint's XML range."""
    direction = np.ones(len(jm.items), dtype=np.int8)
    rad_mid = 0.5 * (jm.xml_low() + jm.xml_high())
    return rad_to_raw(rad_mid, jm, direction)


def _make_loop(model, jm, bus, execute=True, slow=1.0, ema_alpha=1.0,
               prev_actions_n=1, action_scale=0.07, qpos_bias=None, compliance=None,
               interp_hz=15.0):
    # Default interp_hz = control rate -> one sub-target per tick, so each
    # test tick sleeps only one wall tick.
    if qpos_bias is None:
        qpos_bias = np.zeros(len(jm.items))
    if compliance is None:
        compliance = np.zeros(len(jm.items))
    return ArmLoop(model=model, n_substeps=10, jm=jm, bus=bus,
                   action_scale=action_scale, prev_actions_n=prev_actions_n,
                   execute=execute, ema_alpha=ema_alpha, slow=slow,
                   interp_hz=interp_hz, qpos_bias=qpos_bias, compliance=compliance)


def test_dry_run_never_writes_or_torques(model, jm):
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=False)
    loop.boot()
    loop.tick(np.ones(6))
    assert bus.writes == []
    assert not bus.torque_on
    assert bus.kp is None and bus.deadzone is None and bus.torque_limit is None


def test_execute_boot_sets_gains_and_torque(model, jm):
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=True)
    loop.boot()
    assert bus.torque_on
    assert bus.kp == SERVO_POSITION_KP
    assert bus.deadzone == SERVO_POSITION_DEADZONE
    assert bus.torque_limit == SERVO_TORQUE_LIMIT


def test_default_rollout_matches_baked_fit(model, jm):
    """Keep the original XML fit paired with its actual servo registers."""
    fit = json.loads((REPO_ROOT / "sysid_logs/fit.json").read_text())
    settings = fit["servo_settings"]
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, interp_hz=INTERP_HZ)
    loop.boot()
    loop.tick(np.ones(model.nu))
    assert len(bus.writes) == loop.n_interp == loop.n_substeps == 10
    assert bus.motion_settings == [(settings["speed"], settings["accel"])] * (1 + loop.n_interp)
    assert list(bus.kp) == settings["position_kp"]
    assert loop.profile.v_max == settings["speed"] * SERVO_SPEED_UNIT_RAD_S
    assert loop.profile.a_max == settings["accel"] * SERVO_ACCEL_UNIT_RAD_S2
    # The fitted MuJoCo gains and register values have different units.
    assert [model.actuator(i).name for i in range(model.nu)] == fit["joint_order"]
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], fit["absolute"]["kp_per_joint"],
                               atol=.005, rtol=0)


def test_repeated_boot_resets_episode_state_and_end_holds_torque(model, jm):
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=True, ema_alpha=0.5,
                      prev_actions_n=2)
    loop.boot()
    loop.tick(np.ones(6))
    assert np.any(loop.prev_actions)
    assert loop._action_ema is not None
    assert loop._stream_deadline is not None

    loop.end_episode()
    assert bus.torque_on

    loop.boot()
    assert bus.torque_on
    np.testing.assert_array_equal(loop.prev_actions, np.zeros((2, 6)))
    assert loop._action_ema is None
    assert loop._stream_deadline is None
    np.testing.assert_array_equal(loop.ctrl_target, loop.qpos)
    np.testing.assert_array_equal(loop.profile.pos, loop.qpos)
    np.testing.assert_array_equal(loop.profile.vel, np.zeros(6))
    assert np.isnan(loop.last_stream_ms)
    assert np.isnan(loop.last_read_ms)
    assert np.isnan(loop.last_window_ms)


def test_tick_matches_training_shaping(model, jm):
    """The raw command on the bus must equal action_to_target -> rad_to_raw ->
    clamp, i.e. exactly the training-time semantics plus the safety clamp."""
    raw0 = _mid_raw(jm)
    bus = FakeBus(raw0)
    loop = _make_loop(model, jm, bus, execute=True)
    qpos0 = loop.boot()

    action = np.full(6, 0.5)
    loop.tick(action)

    expected_qpos = action_to_target(qpos0, action, loop.action_scale,
                                     jm.xml_low(), jm.xml_high())
    expected_raw = clamp_raw_delta(raw0, rad_to_raw(expected_qpos, jm, loop.limiter.direction),
                                   loop.max_raw_delta)
    assert np.array_equal(bus.writes[-1], expected_raw)
    assert np.array_equal(loop.prev_raw_target, expected_raw)


def test_below_deadzone_action_commands_no_motion(model, jm):
    """|action|=0.05 at action_scale=0.07 is ~2.3 raw units < deadzone -> the
    bus must be commanded to hold position."""
    raw0 = _mid_raw(jm)
    bus = FakeBus(raw0)
    loop = _make_loop(model, jm, bus, execute=True)
    loop.boot()
    loop.tick(np.full(6, 0.05))
    assert np.array_equal(bus.writes[-1], raw0)


def test_qvel_is_sim_time_regardless_of_slow(model, jm):
    """Under --slow the arm covers the same per-tick delta in more wall time;
    the reported qvel must stay in sim-time units (training distribution)."""
    action = np.full(6, 0.5)
    qvels = []
    profiles = []
    for slow in (1.0, 3.0):
        bus = FakeBus(_mid_raw(jm))
        loop = _make_loop(model, jm, bus, execute=True, slow=slow)
        qpos0 = loop.boot()
        loop.tick(action)
        expected = (raw_to_rad(bus.raw, jm, loop.limiter.direction) - qpos0) / loop.control_dt
        np.testing.assert_allclose(loop.qvel, expected)
        qvels.append(loop.qvel.copy())
        profiles.append(np.concatenate([loop.profile.pos, loop.profile.vel]))
    np.testing.assert_allclose(qvels[0], qvels[1])
    np.testing.assert_array_equal(profiles[0], profiles[1])


def test_prev_actions_buffer_shifts(model, jm):
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=False, prev_actions_n=2)
    loop.boot()
    a1 = np.full(6, 0.3, dtype=np.float64)
    a2 = np.full(6, -0.7, dtype=np.float64)
    loop.tick(a1)
    loop.tick(a2)
    np.testing.assert_allclose(loop.prev_actions[0], a1.astype(np.float32))
    np.testing.assert_allclose(loop.prev_actions[1], a2.astype(np.float32))


def test_ema_smoothing_applies_to_buffer_and_command(model, jm):
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=False, ema_alpha=0.5)
    loop.boot()
    loop.tick(np.ones(6))
    smoothed = loop.tick(np.zeros(6))
    np.testing.assert_allclose(smoothed, np.full(6, 0.5))
    np.testing.assert_allclose(loop.prev_actions[-1], np.full(6, 0.5, dtype=np.float32))


def test_qpos_bias_subtracted_on_read_and_added_on_write(model, jm):
    """The qpos the policy sees must be the true joint angle (encoder angle minus
    the calibration bias), and a hold action must still command the present raw —
    i.e. the bias is inverted on the write so it doesn't shift the arm."""
    raw0 = _mid_raw(jm)
    direction = np.ones(len(jm.items), dtype=np.int8)
    bias = np.array([0.0, -0.03, 0.16, -0.08, 0.01, 0.0])
    bus = FakeBus(raw0)
    loop = _make_loop(model, jm, bus, qpos_bias=bias)
    qpos0 = loop.boot()

    # obs qpos is the true joint angle = encoder angle - bias
    np.testing.assert_allclose(qpos0, raw_to_rad(raw0, jm, direction) - bias)

    # A below-deadzone (hold) action: target_true == qpos0, so adding the bias
    # back must round-trip to the original raw — no spurious motion from the bias.
    loop.tick(np.zeros(6))
    assert np.array_equal(bus.writes[-1], raw0)


def test_compliance_applied_on_read_and_inverted_on_write(model, jm):
    """With a non-zero gravity compliance the read subtracts the load-dependent
    deflection (so the policy sees the deflected true angle, distinct from the
    bias-only reading) and a hold action still round-trips to the present raw — the
    read/write mapping stays an exact inverse to first order, so the arm doesn't drift.
    """
    from real.calib.compliance import COMP_JOINTS, gravity_deflection

    raw0 = _mid_raw(jm)
    direction = np.ones(len(jm.items), dtype=np.int8)
    bias = np.array([0.0, -0.03, 0.16, -0.08, 0.01, 0.0])
    compliance = np.zeros(6)
    compliance[list(COMP_JOINTS)] = [0.15, 0.07, -0.30]   # rad per N.m
    bus = FakeBus(raw0)
    loop = _make_loop(model, jm, bus, qpos_bias=bias, compliance=compliance)
    qpos0 = loop.boot()

    # obs qpos = (encoder angle - bias) - deflection, and the deflection is non-trivial.
    q_bc = raw_to_rad(raw0, jm, direction) - bias
    defl = gravity_deflection(model, loop.limiter.data, jm.qposadr(), q_bc, compliance)
    np.testing.assert_allclose(qpos0, q_bc - defl)
    assert np.abs(defl[list(COMP_JOINTS)]).max() > np.radians(0.1)   # deflection matters

    # A hold action must still command the present raw (round-trips through the inverse).
    loop.tick(np.zeros(6))
    assert np.array_equal(bus.writes[-1], raw0)


def test_boot_aborts_on_pose_outside_calibration(model, jm):
    """A boot pose past the XML joint range (bad calibration) must abort
    before any torque is enabled."""
    frac = -0.2 / (jm.xml_high() - jm.xml_low())  # 0.2 rad below xml_low
    raw_bad = np.round(jm.cal_min() + frac * (jm.cal_max() - jm.cal_min())).astype(np.int64)
    bus = FakeBus(raw_bad)
    loop = _make_loop(model, jm, bus, execute=True)
    with pytest.raises(SystemExit):
        loop.boot()
    assert not bus.torque_on


def test_tick_period_absorbs_inter_tick_overhead(model, jm):
    """The start-to-start period must hold wall_tick: the work between ticks
    (encoder read, predict, lockstep sim, logging) shrinks the streaming
    window instead of stretching the period."""
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=True)
    loop.boot()
    overhead = 0.020  # ~3x the overhead measured on real rollouts
    starts = []
    for _ in range(4):
        starts.append(time.monotonic())
        loop.tick(np.full(6, 0.2))
        time.sleep(overhead)  # stand-in for the inter-tick work
    periods = np.diff(starts)
    # The first period is stretched (the schedule anchors at the first tick
    # with a full window); steady state must hold wall_tick, not
    # wall_tick + overhead.
    np.testing.assert_allclose(periods[1:], loop.wall_tick, atol=0.010)
    # The telemetry shows the overhead eaten out of the streaming window.
    assert loop.last_window_ms < loop.wall_tick * 1e3 - overhead * 1e3 / 2


def test_stall_reanchors_without_burst(model, jm):
    """After a stall longer than a whole tick the late action must be written
    through immediately (one write, not n_interp back-to-back), and the
    schedule must re-anchor so the next tick spans a full wall tick again —
    never a burst of back-to-back per-tick deltas."""
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus, execute=True, interp_hz=100.0)
    assert loop.n_interp > 1
    loop.boot()
    action = np.full(6, 0.2)
    loop.tick(action)                    # anchors; paces a full wall tick
    n_writes_paced = len(bus.writes)
    assert n_writes_paced == loop.n_interp
    time.sleep(loop.wall_tick + 0.030)   # stall: overran the whole window
    t0 = time.monotonic()
    loop.tick(action)                    # late: immediate write-through
    t1 = time.monotonic()
    assert len(bus.writes) == n_writes_paced + 1
    assert t1 - t0 < 0.5 * loop.wall_tick
    loop.tick(action)                    # re-anchored: full window again
    t2 = time.monotonic()
    assert len(bus.writes) == n_writes_paced + 1 + loop.n_interp
    np.testing.assert_allclose(t2 - t0, loop.wall_tick, atol=0.010)


def test_interrupted_rollout_cancels_pending_motion(model, jm):
    bus = StalledBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus)
    loop.boot()
    loop.tick(np.ones(6))
    assert np.any(bus.writes[-1] != bus.raw)
    loop.end_episode({}, lambda: True)
    np.testing.assert_array_equal(bus.writes[-1], bus.raw)
    assert bus.torque_on


@pytest.mark.parametrize("env_name", ["reach", "lift"])
def test_normal_finish_parks_and_holds(model, jm, env_name):
    from real.rollout.rollout_common import load_env_cfg
    from real.twin.constants import FOLDED_REST_QPOS

    cfg, _, _, _ = load_env_cfg(env_name)
    bus = FakeBus(_mid_raw(jm))
    loop = _make_loop(model, jm, bus)
    loop.boot()
    loop.sub_dt = 0
    loop.end_episode(cfg["rest"], lambda: False)
    expected = loop.limiter.encode(np.asarray(FOLDED_REST_QPOS))
    np.testing.assert_array_equal(bus.writes[-1], expected)
    assert bus.torque_on
    loop.set_execute(False)
    loop.boot()
    before = len(bus.writes)
    loop.end_episode(cfg["rest"], lambda: False)
    assert len(bus.writes) == before and bus.torque_on
