"""Fit a completed bare-wrist recording without modifying training assets.

The CSV contains calibrated, limited commands, so apply the session profile
directly. The baseline uses the shipping XML and firmware settings with the
same commands. Fit one effective stiffness per axis (a common register P
does not imply equal joint stiffness), plus shared damping, friction, rotor
inertia and filter time. Hold out the reach and extended hold. Never change
link inertias to absorb a missing payload. The camera and bracket are a
separate welded body added by src.sim.scene for mounted training.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
from scipy.optimize import least_squares

from real.twin.constants import SERVO_ACCEL, SERVO_POSITION_KP, SERVO_SPEED
from real.twin.mapping import JOINT_NAMES
from src.control.servo_profile import ServoProfile
from sysid.fitted_drive import configure
from sysid.io import read_log
from sysid.replay_sim import DEFAULT_XML, n_substeps_for
from sysid.trajectories import SETTLE_S, SYSID_HZ, TRAJECTORIES

HOLDOUT = ("multijoint_reach", "stretch_hold")


@dataclass
class Trace:
    name: str
    command: np.ndarray
    measured: np.ndarray


def read_session(folder):
    if not (folder / "complete").is_file():
        raise ValueError(f"Incomplete recording: {folder}")
    settings = json.loads((folder / "settings.json").read_text())
    if settings["hz"] != SYSID_HZ or set(settings["trajectories"]) != set(TRAJECTORIES):
        raise ValueError("Expected a complete full-rate System ID session")
    traces, intervals = [], []
    for name in settings["trajectories"]:
        _, command, measured = read_log(folder / f"{name}.csv")
        with np.load(folder / f"{name}.npz") as counts:
            t = counts["t_s"]
            jumps = np.abs(np.diff(counts["command"], axis=0))
            if (command.shape != counts["command"].shape or measured.shape != counts["measured"].shape
                    or len(t) != len(command) or np.any(jumps > settings["raw_limit"])
                    or not np.isfinite([command, measured]).all()):
                raise ValueError(f"Bad command or measurement in {name}")
            intervals.extend(np.diff(t))
        traces.append(Trace(name, command, measured))
    if not np.allclose(intervals, 1 / SYSID_HZ, rtol=0.1):
        raise ValueError("Irregular sample timing requires timestamp-aware replay")
    return settings, traces, np.percentile(intervals, [0, 50, 100]) * 1000


def bare_model():
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist_payload") >= 0:
        raise ValueError("Bare-arm fit cannot include the wrist payload")
    return model


class Replay:
    """Precompute the open-loop profile once, then batch MuJoCo trajectories."""

    def __init__(self, model, traces, speed, accel):
        self.model = model
        self.traces = traces
        assert [model.actuator(i).name for i in range(model.nu)] == JOINT_NAMES
        self.addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.steps = n_substeps_for(model)
        dt = model.opt.timestep
        self.settle = round(SETTLE_S / dt)
        profile = ServoProfile(model.nu, speed, accel)
        length = max(len(t.command) for t in traces) * self.steps + self.settle
        self.controls = np.empty((len(traces), length, model.nu))
        state_type = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.initial = np.empty((len(traces), mujoco.mj_stateSize(model, state_type)))
        data = mujoco.MjData(model)
        for i, trace in enumerate(traces):
            command = trace.command
            previous = command[0]
            mujoco.mj_resetData(model, data)
            data.qpos[self.addr] = previous
            data.act[:] = previous
            mujoco.mj_getState(model, data, self.initial[i], state_type)
            self.controls[i, :self.settle] = previous
            profile.reset(previous)
            k = self.settle
            for target in command:
                self.controls[i, k:k+self.steps] = profile.tick(previous, target, self.steps, dt)
                k += self.steps
                previous = target
            self.controls[i, k:] = previous

    def errors(self, pool, workers):
        states, _ = pool.rollout(self.model, workers, self.initial, self.controls, chunk_size=1)
        # FULLPHYSICS begins with time followed by qpos. Read the end of each tick.
        samples = states[:, self.settle+self.steps-1::self.steps, 1+self.addr]
        return {t.name: samples[i, :len(t.measured)] - t.measured for i, t in enumerate(self.traces)}


def metrics(errors):
    degrees = np.degrees(np.concatenate(list(errors.values())))
    return dict(rmse_deg=float(np.sqrt(np.mean(degrees**2))),
                per_joint_deg=np.sqrt(np.mean(degrees**2, axis=0)).tolist())


def parameters(x):
    return dict(kp=x[:6].tolist(), kv=x[6], damping=x[7], armature=x[8], friction=x[9], tau=x[10])


def fit(folder: Path, maxiter: int):
    settings, traces, timing = read_session(folder)
    train = [t for t in traces if t.name not in HOLDOUT]
    held = [t for t in traces if t.name in HOLDOUT]
    model = bare_model()
    workers = [mujoco.MjData(model) for _ in range(6)]
    print(f"Session {folder.name}, {len(train)} fit, {len(held)} held out. Sample ms {timing}")
    with rollout.Rollout(nthread=len(workers)) as pool:
        def score(speed, accel):
            return {key: metrics(Replay(model, group, speed, accel).errors(pool, workers))
                    for key, group in (("train", train), ("held_out", held))}

        old = score(SERVO_SPEED, SERVO_ACCEL)
        configure(model, settings, None)
        matched = score(settings["speed"], settings["accel"])
        print("Original", old, "\nProfile and torque only", matched, flush=True)
        batch = Replay(model, train, settings["speed"], settings["accel"])

        def residual(x):
            configure(model, settings, parameters(x))
            errors = batch.errors(pool, workers)
            return np.concatenate([error.ravel() / np.sqrt(len(error)) for error in errors.values()])

        # Scale the initial stiffness by the register change only as a starting guess.
        kp = model.actuator_gainprm[:, 0] * np.array(settings["position_kp"]) / SERVO_POSITION_KP
        dof = model.jnt_dofadr[model.actuator_trnid[0, 0]]
        start = np.r_[kp, -model.actuator_biasprm[0, 2], model.dof_damping[dof],
                      model.dof_armature[dof], model.dof_frictionloss[dof], model.actuator_dynprm[0, 0]]
        result = least_squares(residual, start, x_scale="jac", diff_step=0.001,
                               bounds=([4.]*6 + [0.05, 0.01, 0.0001, 0, 0.005],
                                       [160.]*6 + [6., 4., 0.1, 0.5, 0.15]),
                               max_nfev=maxiter, verbose=2)
        params = parameters(result.x)
        configure(model, settings, params)
        fitted = score(settings["speed"], settings["accel"])
    report = dict(session=folder.name, wrist_payload_kg=0, joint_order=JOINT_NAMES,
                  servo_settings=settings, interval_ms_min_median_max=timing.tolist(),
                  held_out=HOLDOUT, original=old, matched_profile=matched, fitted=fitted,
                  params=params, optimizer=result.message, evaluations=result.nfev)
    print("Fitted", fitted, params, flush=True)
    (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
