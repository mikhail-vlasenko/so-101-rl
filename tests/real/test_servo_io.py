"""Torque and read-back contracts on a fake Feetech bus."""

from unittest.mock import Mock

import numpy as np
import pytest

from real.twin.servo_io import ServoBus


def test_disconnect_never_releases_unless_requested():
    for release in (False, True):
        bus = ServoBus("fake", [1])
        port = bus.port_handler = Mock()
        bus.disable_torque_all = Mock()
        if release:
            bus.close(disable_torque=True)
        else:
            bus.close()
        assert bus.disable_torque_all.call_count == int(release)
        port.closePort.assert_called_once()


@pytest.mark.parametrize("bad_register", [None, 21, 42, 46, 48, 33, "stale"])
def test_hold_verifies_gains_goal_and_cap_before_enable(bad_register):
    bus = ServoBus("fake", [1])
    bus.set_position_kp = Mock()
    bus.set_position_deadzone = Mock()
    bus.set_torque_limit = Mock()
    bus.write_all = Mock()
    bus.enable_torque_all = Mock()
    regs = [0] * 64
    regs[21] = 8
    regs[26:28] = [1, 1]
    regs[41:50] = [40, 0, 8, 0, 0, 220, 5, 155, 2]
    bus.read_registers = lambda sid, start, n: regs[start:start+n]
    args = (np.array([2048]), [8], [1], (667,), 1500, 40)
    if bad_register == "stale":
        with pytest.raises(TimeoutError):
            bus.start_hold(*args, before_enable=Mock(side_effect=TimeoutError))
        bus.write_all.assert_called_once()
        bus.enable_torque_all.assert_not_called()
    elif bad_register is None:
        bus.start_hold(*args)
        bus.enable_torque_all.assert_called_once()
    else:
        regs[bad_register] += 1
        with pytest.raises(RuntimeError, match="servo 1"):
            bus.start_hold(*args)
        bus.enable_torque_all.assert_not_called()


def tuning_bus():
    bus = ServoBus("fake", list(range(1, 7)))
    regs = {}
    for sid, p in enumerate((8, 24, 32, 32, 32, 8), 1):
        r = regs[sid] = [0] * 86
        r[16:18] = [232, 3]
        r[21:24] = [p, 32, 0]
        r[28:30] = [54, 1]
        r[36] = 80
        r[40:42] = [1, 40]
        r[48:50] = [155, 2]
        r[55] = 1
        r[85] = 50

    class Packet:
        def readTxRx(self, sid, addr, n):
            return regs[sid][addr:addr+n], 0, 0

        def writeTxRx(self, sid, addr, n, data):
            assert addr not in (40, 42, 55)
            r = regs[sid]
            if addr == 41:
                data = [min(data[0], r[85])]
            r[addr:addr+n] = data
            return 0, 0

    bus.packet_handler = Packet()
    return bus, regs


@pytest.mark.parametrize("fail", ["none", "readback", "interrupt", "setup_stop", "unlocked"])
def test_lerobot_tuning_restores_after_stop_and_partial_setup(fail):
    from contextlib import nullcontext
    from copy import deepcopy
    from real.diagnostics.probe_tuning import lerobot_tuning
    from real.diagnostics.trial_config import load_trials
    from pathlib import Path

    cfg = load_trials(Path(__file__).resolve().parents[2])["lerobot"]
    bus, regs = tuning_bus()
    if fail == "unlocked":
        regs[2][55] = 0
    before = deepcopy(regs)
    write = bus.packet_handler.writeTxRx

    def reject_acceleration(sid, addr, n, data):
        if sid == 3 and addr == 85 and data == [254]:
            return 0, 0
        return write(sid, addr, n, data)

    if fail == "readback":
        bus.packet_handler.writeTxRx = reject_acceleration
    def stopped():
        return fail == "setup_stop" and regs[2][41] == 254

    errors = {"readback": "servo 3 register 85", "interrupt": "stop trial", "unlocked": "unlocked"}
    with pytest.raises(RuntimeError, match=errors[fail]) if fail in errors else nullcontext():
        with lerobot_tuning(bus, cfg, stopped, accel=cfg["acceleration"]):
            if fail == "setup_stop":
                assert stopped() and regs[3] == before[3]
            else:
                for sid, r in regs.items():
                    assert r[21:24] == [16, 32, 0]
                    assert r[41] == r[85] == 254
                    assert r[40] == r[55] == 1
                    assert int.from_bytes(r[48:50], "little") == (500 if sid == 6 else 667)
                assert regs[6][16:18] == [244, 1]
                assert regs[6][28:30] == [250, 0]
                assert regs[6][36] == 25
                if fail == "interrupt":
                    raise RuntimeError("stop trial")
    assert regs == before


@pytest.mark.parametrize("pan_gain,requested,profile,joint,amplitude", [
    (None, 254, "triangle", "shoulder_pan", 400),
    (8, 254, "triangle", "shoulder_pan", 400),
    (12, 254, "triangle", "shoulder_pan", 400),
    (12, 120, "triangle", "shoulder_pan", 400),
    (12, 254, "soft_stop", "shoulder_pan", 400),
    (12, 254, "soft_stop", "elbow_flex", 220),
    (12, 254, "soft_stop", "shoulder_lift", 120),
    (12, 254, "soft_stop", "coordinated", 220),
    (12, 254, "direct_turns", "coordinated", 220),
])
def test_lerobot_panel_arguments_match_the_actual_sweep(
        monkeypatch, tmp_path, pan_gain, requested, profile, joint, amplitude):
    import signal
    import sys
    from scripts import shake_probe as probe
    from panel.trial_plan import Sweep
    from panel.motion import observation, review
    from panel.registry import get_spec, build_command
    from copy import deepcopy

    bus, regs = tuning_bus()
    before = deepcopy(regs)
    start = np.array([2186, 1073, 3132, 2293, 1982, 1684])
    pos = start.copy()
    writes = []

    def hold(raw, kp, dz, limit, speed, accel, should_stop):
        assert tuple(kp) == probe.PROBE_POSITION_KP
        assert accel == probe.PROBE_ACCEL
        assert not should_stop()

    def write(raw, speed, accel):
        assert accel == requested
        assert all(r[41] == accel and r[85] == 254 for r in regs.values())
        assert [r[21] for r in regs.values()] == [pan_gain or 16, 16, 16, 16, 16, 16]
        pos[:] = raw
        writes.append(raw.copy())

    bus.connect = lambda: None
    bus.start_hold = hold
    bus.read_all = lambda: pos.copy()
    bus.write_all = write
    def read_pos_speed(sid):
        assert sid == bus.servo_ids[probe.JOINT_NAMES.index(joint)]
        return pos[sid - 1], 0

    bus.read_pos_speed = read_pos_speed
    monkeypatch.setattr(signal, "signal", lambda sig, handler: None)
    monkeypatch.setattr(probe, "ServoBus", lambda port, ids: bus)
    monkeypatch.setattr(probe, "REPO_ROOT", tmp_path)
    for folder in ("so101", "conf"):
        (tmp_path / folder).symlink_to(probe.FOLLOWER_CALIBRATION_PATH.parents[1] / folder)
    t = iter(np.arange(0, 60, .001))
    monkeypatch.setattr(probe.time, "monotonic", lambda: next(t))
    monkeypatch.setattr(probe.time, "sleep", lambda duration: None)
    pan = joint == "shoulder_pan"
    trial = Sweep(joint, "mid", amplitude, 650, profile=profile, accel=requested, tuning="lerobot",
                  kp=pan_gain if pan else None, pan_kp=None if pan else pan_gain)
    argv = build_command(get_spec("shake_probe"), trial.arguments(), stream_port=None)
    monkeypatch.setattr(sys, "argv", argv[1:])
    assert probe.main() == 0
    assert not writes and regs == before
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--execute"])
    assert probe.main() == 0
    assert regs == before
    np.testing.assert_array_equal(writes[-1], start)
    csv, = (tmp_path / "rollouts").glob("*.csv")
    assert observation(csv).sweep == trial
    if joint == "coordinated":
        data = np.loadtxt(csv, delimiter=",", skiprows=2)
        np.testing.assert_array_equal(data[:, 1:4], data[:, 4:7])
        assert np.all(np.ptp(data[:, 1:4], axis=0) > 150)
        channels = review(csv, True)["channels"]
        assert [c["kp"] for c in channels.values()] == [12, 16, 16]
        assert all(c["error"] == 0 for c in channels.values())
    else:
        assert np.ptp(np.array(writes)[:, 0]) == (800 if pan else 0)
        assert np.ptp(np.loadtxt(csv, delimiter=",", skiprows=2)[:, 1]) == 2 * amplitude
    assert f"tuning=lerobot kp={trial.gain}" in csv.read_text().splitlines()[0]
    assert f"accel={requested} " in csv.read_text().splitlines()[0]


@pytest.mark.parametrize("event", ["preview", "stop", "tracking", "complete"])
def test_sysid_tuned_session(monkeypatch, tmp_path, event):
    from copy import deepcopy
    import json
    import signal
    import sys

    from panel.registry import get_spec, build_command
    from sysid import record_real as rec
    from sysid.io import read_log

    bus, regs = tuning_bus()
    before = deepcopy(regs)
    start = np.array([2139, 1150, 3130, 2293, 1982, 1684])
    pos = start.copy()
    writes = []
    handlers = {}
    bus.connect = Mock()
    bus.close = Mock()
    bus.start_hold = Mock()
    bus.read_all = lambda: pos.copy()

    def write(raw, speed, accel):
        if accel == rec.PROBE_ACCEL:
            assert event in ("stop", "tracking")
            np.testing.assert_array_equal(raw, pos)
        else:
            assert accel == 254
            assert [r[21] for r in regs.values()] == [12, 16, 16, 16, 16, 16]
        pos[:] = raw
        writes.append(raw.copy())
        if len(writes) == 500:
            if event == "stop":
                pos[0] += 2
                handlers[signal.SIGINT](signal.SIGINT, None)
        if event == "tracking" and accel == 254 and len(writes) >= 500:
            pos[0] += 200

    bus.write_all = write
    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.update({sig: handler}))
    monkeypatch.setattr(rec, "ServoBus", lambda port, ids: bus)
    monkeypatch.setattr(rec, "OUT_DIR", tmp_path)
    monkeypatch.setattr(rec.time, "sleep", lambda wait: None)
    values = {"tuning": "motion", "all": "on", "execute": "" if event == "preview" else "on"}
    argv = build_command(get_spec("sysid_record"), values, stream_port=None)
    monkeypatch.setattr(sys, "argv", argv[1:])
    if event == "tracking":
        with pytest.raises(RuntimeError, match="tracking error"):
            rec.main()
    else:
        assert rec.main() == (130 if event == "stop" else 0)
    bus.close.assert_called_once_with()
    assert regs == before
    if event == "preview":
        bus.start_hold.assert_not_called()
        assert not writes and not list(tmp_path.iterdir())
        return
    bus.start_hold.assert_called_once()
    folder, = (tmp_path / "sessions").iterdir()
    assert json.loads((folder / "settings.json").read_text())["accel"] == 254
    if event != "complete":
        assert not (folder / "complete").exists()
        assert not list(folder.glob("*.csv"))
        if event == "stop":
            assert len(writes) == 501
        return
    assert (folder / "complete").exists()
    np.testing.assert_array_equal(pos, start)
    for name, trajectory in rec.TRAJECTORIES.items():
        t, command, measured = read_log(folder / f"{name}.csv")
        assert len(t) == len(trajectory)
        np.testing.assert_array_equal(command, measured)
        with np.load(folder / f"{name}.npz") as counts:
            assert np.all(np.diff(counts["t_s"]) > 0)
            np.testing.assert_array_equal(counts["command"], counts["measured"])


@pytest.mark.parametrize("failure", [None, "cap", "ceiling", "gain", "lock", "partial"])
def test_calibrated_hold_verifies_all_six_servos_before_enable(failure):
    from real.twin.constants import SERVO_ACCEL, SERVO_POSITION_KP, SERVO_SPEED, SERVO_TORQUE_LIMITS

    bus, regs = tuning_bus()
    bus.enable_torque_all = Mock()
    if failure == "gain":
        regs[3][22] = 0
    if failure == "lock":
        regs[6][55] = 0
    if failure == "partial":
        bus.present_mask[4] = False

    def write_byte(sid, addr, value):
        regs[sid][addr] = value
        return 0, 0

    def write_word(sid, addr, value):
        if failure != "cap" or sid != 6:
            regs[sid][addr:addr+2] = value.to_bytes(2, "little")
        return 0, 0

    def motion(raw, speed, accel):
        for sid, goal in zip(bus.servo_ids, raw.tolist(), strict=True):
            regs[sid][41] = min(accel, regs[sid][85])
            write_word(sid, 42, goal)
            write_word(sid, 46, speed)

    bus.packet_handler.write1ByteTxRx = write_byte
    bus.packet_handler.write2ByteTxRx = write_word
    if failure == "ceiling":
        bus.packet_handler.writeTxRx = lambda sid, addr, n, data: (0, 0)
    bus.write_all = motion
    pose = np.arange(2048, 2054)
    if failure:
        with pytest.raises(RuntimeError, match="servo"):
            bus.start_calibrated_hold(pose)
        bus.enable_torque_all.assert_not_called()
        return
    bus.start_calibrated_hold(pose)
    bus.enable_torque_all.assert_called_once()
    for i, r in enumerate(regs.values()):
        assert r[21] == SERVO_POSITION_KP[i]
        assert r[41] == r[85] == SERVO_ACCEL
        assert int.from_bytes(r[42:44], "little") == pose[i]
        assert int.from_bytes(r[46:48], "little") == SERVO_SPEED
        assert int.from_bytes(r[48:50], "little") == SERVO_TORQUE_LIMITS[i]


@pytest.mark.parametrize("bad", [None, 40, 16, 28, 36])
def test_wrist_requires_unpowered_bus_and_matching_protection(bad):
    from src.policy.settings import config
    from real.rollout.wrist_io import Live

    cfg = config()
    source = Live(cfg.wrist_rollout, 10)
    bus, regs = tuning_bus()
    source.bus = bus
    for r in regs.values():
        r[40] = 0
        r[28:30] = [250, 0]
        r[36] = 25
    if bad is None:
        source.check_protection(cfg.motion_trials.lerobot)
        return
    regs[6][bad] += 1
    with pytest.raises(RuntimeError, match="Servo 6"):
        source.check_protection(cfg.motion_trials.lerobot)
