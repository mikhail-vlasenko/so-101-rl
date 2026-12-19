"""Check the full guided sequence against the measured folded start."""

import mujoco
import numpy as np
import pytest

from panel.trial_plan import CONFIG, sequence
from real.calib.calibration import load_calibration, load_compliance
from real.calib.compliance import encoder_raw_to_true
from scripts.shake_probe import (
    center_for_pose, check_path, FOLLOWER_CALIBRATION_PATH, JOINT_NAMES, load_joint_maps, REPO_ROOT,
)


@pytest.mark.parametrize("start", [
    [2255, 1046, 3141, 2289, 1982, 1684],
    [2243, 1065, 3134, 2292, 1982, 1684],
    [2186, 1073, 3132, 2293, 1982, 1684],
    [2113, 1124, 3130, 2293, 1982, 1684],
])
def test_all_guided_paths_from_recorded_pose(start):
    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "so101/scene.xml"))
    jm = load_joint_maps(model, FOLLOWER_CALIBRATION_PATH)
    raw = np.array(start)
    data = mujoco.MjData(model)
    for pose, cm in (("upright", 13), ("mid", 26), ("extended", 33)):
        center = center_for_pose(raw, pose, CONFIG)
        qpos = encoder_raw_to_true(model, data, jm, np.ones(6), center,
                                   load_calibration(), load_compliance())
        data.qpos[jm.qposadr()] = qpos
        mujoco.mj_forward(model, data)
        base = data.xanchor[model.joint("shoulder_pan").id]
        tip = data.site("gripperframe").xpos
        assert np.linalg.norm((tip - base)[:2]) * 100 == pytest.approx(cm, abs=1)

    for sweep, _ in sequence([]):
        idx = JOINT_NAMES.index(sweep.joint)
        center = center_for_pose(raw, sweep.pose, CONFIG)
        np.testing.assert_array_equal(center[1:4], CONFIG["postures"][sweep.pose])
        check_path(model, jm, raw, idx, sweep.amplitude, center)
    with pytest.raises(ValueError, match="Outside calibration"):
        check_path(model, jm, raw, JOINT_NAMES.index("elbow_flex"), 80, raw)


def test_posture_setup_and_return_are_interruptible(monkeypatch):
    from types import SimpleNamespace
    from scripts import shake_probe as probe

    start = np.array([2302, 1042, 3137, 2283, 1979, 1684])
    center = center_for_pose(start, "extended", CONFIG)
    writes = []
    bus = SimpleNamespace(write_all=lambda raw, speed, accel: writes.append(raw.copy()))
    args = SimpleNamespace(write_hz=probe.INTERP_HZ, speed=probe.SERVO_SPEED,
                           accel=probe.SERVO_ACCEL)
    monkeypatch.setattr(probe.time, "sleep", lambda duration: None)
    for a, b in ((start, center), (center, start)):
        writes.clear()
        probe.stage_pose(bus, a, b, CONFIG["posture_speed"], args, lambda: False)
        np.testing.assert_array_equal(writes[-1], b)
        deltas = np.diff(np.vstack([a, *writes]), axis=0)
        assert not np.any(deltas[:, [0, 4, 5]])
        assert np.max(np.abs(deltas)) <= np.ceil(CONFIG["posture_speed"] / args.write_hz)
        writes.clear()
        probe.stage_pose(bus, a, b, CONFIG["posture_speed"], args, lambda: len(writes) == 80)
        assert len(writes) == 80
        assert min(a[2], b[2]) < writes[-1][2] < max(a[2], b[2])


@pytest.mark.parametrize("pose", list(CONFIG["postures"]))
@pytest.mark.parametrize("profile", ["soft_stop", "direct_turns"])
def test_coordinated_policy_path_and_readback(pose, profile):
    from real.diagnostics.coordinated import plan_route
    from real.diagnostics.trial_config import coordinated_ranges

    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "so101/scene.xml"))
    jm = load_joint_maps(model, FOLLOWER_CALIBRATION_PATH)
    raw = np.array([2107, 1136, 3130, 2293, 1982, 1684])
    center = center_for_pose(raw, pose, CONFIG)
    route = plan_route(model, jm, None, center, CONFIG, profile)
    packets = route.packets
    check_path(model, jm, raw, 0, 0, center, packets)
    assert route.policy_hz == pytest.approx(15)
    assert 1 / route.step_s == pytest.approx(150)
    assert route.step_s == pytest.approx(model.opt.timestep)
    assert len(packets) % 10 == 0
    assert np.all(packets[:, 3:] == center[3:])
    np.testing.assert_array_equal(packets[-1], center)
    assert np.all(np.abs(packets[:, :3] - center[:3]) <= coordinated_ranges(CONFIG))
    assert np.max(np.abs(np.diff(np.vstack([center, packets]), axis=0))) <= 5
    legs = np.diff([[0, 0, 0], *CONFIG["coordinated"]["waypoints"]], axis=0)
    cruise = np.max(np.abs(legs), axis=1).sum() / CONFIG["coordinated"]["speed"]
    stops = 1 if profile == "direct_turns" else len(legs)
    expected = cruise + stops * CONFIG["stop_ramp_s"] / 2
    assert expected <= len(packets) * route.step_s <= expected + 1 / route.policy_hz
    assert np.max(np.abs(packets[-11] - center)) <= 2
    for axis in range(3):
        directions = np.sign(np.diff(packets[:, axis]))
        assert np.count_nonzero(np.diff(directions[directions != 0])) >= 3


@pytest.mark.parametrize("reason", ["operator", "lag", "complete"])
def test_coordinated_stop_and_tracking_limit(monkeypatch, reason):
    from types import SimpleNamespace
    from real.diagnostics.coordinated import Route, record_route
    from scripts import shake_probe as probe

    center = np.full(6, 2000)
    target = center + [10, 5, -6, 0, 0, 0]
    route = Route(np.array([target, center]), 0.01, 15, np.array([100, 100, 100]))
    writes = []
    def read():
        value = writes[-1].copy()
        if reason == "lag" and len(writes) == 2:
            value[2] += 101
        return value

    bus = SimpleNamespace(write_all=lambda raw, speed, accel: writes.append(raw.copy()), read_all=read)
    args = SimpleNamespace(speed=probe.SERVO_SPEED, accel=254, center_hold_s=1.5)
    rows = []
    clock = [0.]
    monkeypatch.setattr(probe.time, "monotonic", lambda: clock[0])
    def advance(dt):
        clock[0] += dt

    monkeypatch.setattr(probe.time, "sleep", advance)
    completed = record_route(bus, route, args, rows, lambda: reason == "operator" and len(writes) == 2)
    assert completed == (reason == "complete")
    if completed:
        assert rows[-1][0] >= 1.5
        np.testing.assert_array_equal(writes[-1], center)
    else:
        assert len(writes) == len(rows) == 2
        np.testing.assert_array_equal(writes[-1], target)
