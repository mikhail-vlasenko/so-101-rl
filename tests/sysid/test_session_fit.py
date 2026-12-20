"""Contract checks for replay timing, separation of motor and payload parameters."""

import json

import mujoco
from mujoco import rollout
import numpy as np
from omegaconf import OmegaConf
import pytest

from real.twin.constants import SERVO_ACCEL, SERVO_SPEED, STS3215_STALL_TORQUE_NM
from real.twin.mapping import JOINT_NAMES
from src.sim.scene import lift_scene
from src.control.servo_profile import ServoProfile
from sysid.fitted_drive import ARM_FIT, load_drive
from sysid.replay_sim import n_substeps_for, run_one
from sysid.session_fit import Replay, Trace, bare_model, metrics, read_session
from sysid.trajectories import TRAJECTORIES


def test_batch_matches_single_without_reclamping():
    model = bare_model()
    traces = [Trace(name, TRAJECTORIES[name], np.zeros_like(TRAJECTORIES[name]))
              for name in ("step_elbow_flex", "multijoint_reach")]
    batch = Replay(model, traces, SERVO_SPEED, SERVO_ACCEL)
    with rollout.Rollout(nthread=2) as pool:
        got = batch.errors(pool, [mujoco.MjData(model) for _ in traces])
    for t in traces:
        expected = run_one(model, mujoco.MjData(model), t.command, batch.addr,
                           n_substeps_for(model), np.inf)
        np.testing.assert_allclose(got[t.name], expected, atol=1e-10)


def test_baked_drive_replays_recorded_session():
    """No parameter injection. Replay all recordings through the shipping XML."""
    fit = json.loads(ARM_FIT.read_text())
    _, traces, _ = read_session(ARM_FIT.parent)
    model = bare_model()
    batch = Replay(model, traces, SERVO_SPEED, SERVO_ACCEL)
    with rollout.Rollout(nthread=2) as pool:
        errors = batch.errors(pool, [mujoco.MjData(model) for _ in range(2)])
    for group, held in (("train", False), ("held_out", True)):
        selected = {k: v for k, v in errors.items() if (k in fit["held_out"]) == held}
        observed = metrics(selected)
        print(group, len(selected), observed)
        np.testing.assert_allclose(observed["per_joint_deg"], fit["fitted"][group]["per_joint_deg"],
                                   atol=1e-5, rtol=0)


def test_refuse_partial_capture(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        read_session(tmp_path)


def test_payload_separate_from_fitted_drive(tmp_path):
    cfg = OmegaConf.load("conf/config.yaml")
    settings = cfg.motion_trials.lerobot
    path = tmp_path / "fit.json"
    fit = dict(wrist_payload_kg=0, joint_order=JOINT_NAMES,
               servo_settings=dict(speed=SERVO_SPEED, accel=settings.acceleration,
                                   torque_limit=667, trial_settings=dict(settings)),
               params=dict(kp=[14., 18., 15., 17., 17., 22.], kv=.7,
                           damping=.4, friction=.2, armature=.004, tau=.006))
    path.write_text(json.dumps(fit))
    model = lift_scene(cfg.lift).compile()
    bare = bare_model()
    mount = cfg.lift.mount
    payload = mount.bracket_kg + mount.board_kg + mount.lens_kg
    assert model.body("wrist_payload").mass[0] == pytest.approx(payload)
    assert model.body("gripper").mass[0] == pytest.approx(bare.body("gripper").mass[0])
    for m in (bare, model):
        masses, inertias = m.body_mass.copy(), m.body_inertia.copy()
        profile = load_drive(m, path)
        np.testing.assert_equal(m.body_mass, masses)
        np.testing.assert_equal(m.body_inertia, inertias)
        np.testing.assert_equal(m.actuator_gainprm[:, 0], fit["params"]["kp"])
        assert m.actuator("gripper").forcerange[1] == pytest.approx(
            STS3215_STALL_TORQUE_NM * settings.gripper_torque / 1000)
        assert profile.a_max == ServoProfile(m.nu, accel=settings.acceleration).a_max
    fit["params"] = None
    path.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="Missing fitted motor parameters"):
        load_drive(model, path)
    fit["wrist_payload_kg"] = payload
    path.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="bare-arm"):
        load_drive(model, path)


def test_analysis_uses_recorded_commands(tmp_path, monkeypatch):
    import csv
    import sys
    from sysid import analyze

    monkeypatch.setattr(analyze, "OUT_DIR", tmp_path)
    monkeypatch.setattr(analyze, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze", "--session", ARM_FIT.parent.name, "--no-plots"])
    assert analyze.main() == 0
    with (tmp_path/"report.tsv").open() as report:
        rows = list(csv.DictReader(report, delimiter="\t"))
    assert {row["session"] for row in rows} == {ARM_FIT.parent.name}
    assert len(rows) == (len(TRAJECTORIES) + 1) * len(JOINT_NAMES)
    assert all(np.isfinite(float(row["rmse_real_vs_sim"])) for row in rows)
