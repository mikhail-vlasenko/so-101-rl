"""Offline comparison of an eval_wrist replay and the supervised motion CSVs.

Run MOTION_REPLAY=path/to/replay.npz pytest -s tests/sysid/review_motion_transfer.py
from the repo root. No serial access. All speeds use 100 ms windows like the
panel, but angles here use deployment calibration for comparison with MuJoCo.
Unlogged joints are assumed at their commanded center for gravity correction.
"""

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from panel.motion import observation, recordings
from panel.trial_plan import CONFIG
from real.calib.compliance import encoder_raw_to_true
from real.diagnostics.trial_config import COORDINATED, pan_gains
from real.rollout.rollout_common import load_env_cfg
from src.servo_target import ServoTargetLimiter
from src.units import max_joint_speed_rad_s
from sysid.replay_sim import DEFAULT_XML, max_delta_rad_from_config, n_substeps_for, run_one


def decode(limiter, center, axes, samples):
    raw = np.tile(center, (len(samples), 1))
    raw[:, axes] = samples
    return np.array([encoder_raw_to_true(
        limiter.model, limiter.data, limiter.jm, limiter.direction, row,
        limiter.qpos_bias, limiter.compliance) for row in raw])


def test_motion_transfer():
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
    env = load_env_cfg("lift")[0]
    steps = n_substeps_for(model)
    assert env["use_servo_profile"] and steps == env["n_substeps"]
    dt = model.opt.timestep
    hz = 1 / (dt * steps)
    limiter = ServoTargetLimiter(model, env["action_scale"])
    nominal = np.degrees(max_joint_speed_rad_s(env["action_scale"], hz))
    print("Nominal deg/s", nominal, "raw clamp", limiter.max_raw_delta)
    with np.load(Path(os.environ["MOTION_REPLAY"])) as replay:
        # ctrl has already passed through the profile. It is the moving actuator
        # setpoint, distinct from both the policy action and measured position.
        ctrl = replay["ctrl"]
    width = round(0.1 / dt)
    speed = np.abs(np.degrees(ctrl[width:] - ctrl[:-width])) / (width * dt)
    assert speed.shape[2] == model.nu and np.isfinite(speed).all()
    print("Worlds", speed.shape[1], "setpoint speed p95, p99, peak (deg/s)")
    print(np.percentile(speed, [95, 99, 100], axis=(0, 1)).round(2))
    print("Above nominal (%)", (100 * (speed > nominal).mean(axis=(0, 1))).round(3))

    mid_gain = pan_gains(CONFIG)[1]
    settings = CONFIG["lerobot"]
    seen = set()
    for path in recordings():
        obs = observation(path)
        s = obs.sweep
        if obs.stopped or s.tuning != "lerobot" or s.accel != settings["acceleration"]:
            continue
        combined = s.joint == "coordinated"
        if not combined and (s.joint not in COORDINATED or s.profile != "soft_stop"):
            continue
        if (s.gain if s.joint == COORDINATED[0] else s.pan_kp) != mid_gain:
            continue
        if s.joint != COORDINATED[0] and s.gain != settings["kp"]:
            continue
        if s.speed != CONFIG["coordinated"]["speed"] or s in seen:
            continue
        seen.add(s)
        with path.open() as f:
            meta = dict(item.split("=") for item in f.readline().removeprefix("# ").split())
            rows = np.loadtxt(f, delimiter=",", skiprows=1)
        center = np.fromstring(meta["center_raw"], sep=",", dtype=int)
        t = rows[:, 0]
        assert np.all(np.diff(t) > 0)
        if not combined:
            axis = COORDINATED.index(s.joint)
            q = decode(limiter, center, [axis], rows[:, 2:3])[:, axis]
            use = t >= t[0] + 0.1
            peak = np.max(np.abs(q[use] - np.interp(t[use] - 0.1, t, q))) / 0.1
            print(s.joint, s.pose, "peak deg/s", round(np.degrees(peak), 2))
            continue

        # Row zero is the initial center. Each group of interpolated packets
        # ends at the original 15 Hz limited target. Replay in policy time.
        assert float(meta["policy_hz"]) == pytest.approx(hz)
        stride = round(float(meta["packet_hz"]) / hz)
        ticks = rows[::stride]
        axes = list(range(len(COORDINATED)))
        target = decode(limiter, center, axes, ticks[:, 1:4])
        real = decode(limiter, center, axes, ticks[:, 4:7])
        bound = max_delta_rad_from_config()
        assert np.abs(np.diff(target, axis=0)).max() <= bound
        sim = run_one(model, mujoco.MjData(model), target, limiter.jm.qposadr(), steps, bound)
        stop = np.flatnonzero(np.any(target != target[0], axis=1))[-1] + 1
        print(s.profile, s.pose, "seconds", round(ticks[stop, 0], 3))
        for label, pos in (("sim", sim), ("real", real)):
            error = np.degrees((pos - target)[:, axes])
            rms = np.sqrt(np.mean(error[1:stop + 1] ** 2, axis=0))
            print(label, "moving RMS deg", rms.round(2), "settled deg",
                  np.median(error[-round(0.2 * hz):], axis=0).round(2))
    assert {s.joint for s in seen} == {*COORDINATED, "coordinated"}


def test_coordinated_transfer():
    """Run with DRIVE_FIT=.../fit.json. Hold out every matching three-axis trial."""
    import json
    from mujoco import rollout
    from real.twin.constants import SERVO_ACCEL, SERVO_SPEED
    from sysid.fitted_drive import load_drive
    from sysid.session_fit import Replay, Trace, bare_model, metrics

    path = Path(os.environ["DRIVE_FIT"])
    settings = json.loads(path.read_text())["servo_settings"]
    model = bare_model()
    env = load_env_cfg("lift")[0]
    limiter = ServoTargetLimiter(model, env["action_scale"])
    np.testing.assert_allclose(limiter.qpos_bias, settings["bias"])
    np.testing.assert_allclose(limiter.compliance, settings["compliance"])
    traces = []
    archive = path.parent / "trials"
    trials = sorted(archive.glob("probe_coordinated_trial_*.csv"), reverse=True) if archive.is_dir() else recordings()
    for csv in trials:
        obs = observation(csv)
        if obs.stopped or obs.sweep.joint != "coordinated":
            continue
        with csv.open() as f:
            meta = dict(item.split("=") for item in f.readline().removeprefix("# ").split())
            rows = np.loadtxt(f, delimiter=",", skiprows=1)
        if (int(meta["speed"]) != settings["speed"] or int(meta["accel"]) != settings["accel"]
                or [int(meta["pan_kp"])] + [int(meta["kp"])] * 5 != settings["position_kp"]):
            continue
        center = np.fromstring(meta["center_raw"], sep=",", dtype=int)
        stride = round(float(meta["packet_hz"]) / float(meta["policy_hz"]))
        ticks = rows[::stride]
        axes = list(range(len(COORDINATED)))
        target = decode(limiter, center, axes, ticks[:, 1:4])
        measured = decode(limiter, center, axes, ticks[:, 4:7])
        traces.append(Trace(csv.stem, target, measured))
    assert traces
    report = dict(trials=[t.name for t in traces], joints=COORDINATED)
    with rollout.Rollout(nthread=2) as pool:
        workers = [mujoco.MjData(model) for _ in range(2)]
        for label, speed, accel in (("original", SERVO_SPEED, SERVO_ACCEL),
                                    ("fitted", settings["speed"], settings["accel"])):
            if label == "fitted":
                load_drive(model, path)
            errors = Replay(model, traces, speed, accel).errors(pool, workers)
            report[label] = metrics({key: value[:, axes] for key, value in errors.items()})
            print(label, report[label])
    path.with_name("coordinated_validation.json").write_text(json.dumps(report, indent=2)+"\n")
