"""Record supervised SO-101 identification trajectories, or just check the path.

    python -m sysid.record_real --tuning motion --all

Only --execute enables motion. Check the entire swept volume and cable travel
before starting. The motion preset temporarily applies the panel's coordinated
trial settings. Stop cancels the return and holds the measured pose. Normal
completion returns to the measured start. Neither exit releases torque.

Each run has its own sysid_logs/sessions directory. CSV targets are the actual
limited commands decoded in calibrated simulation coordinates, including any
endpoint saturation. The companion NPZ preserves raw counts and actual sample
times. Only completed trajectories get a CSV. Never fit a second command clamp
to these targets or mix sessions with different servo settings.
"""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import signal
import time

import mujoco
import numpy as np
from omegaconf import OmegaConf

from real.calib.calibration import load_calibration, load_compliance
from real.calib.compliance import encoder_raw_to_true, true_to_encoder_raw
from real.diagnostics.probe_tuning import lerobot_tuning
from real.diagnostics.trial_config import PROBE_ACCEL, PROBE_POSITION_KP, load_trials, pan_gains
from real.twin.constants import (
    INTERP_HZ, SERVO_ACCEL, SERVO_POSITION_DEADZONE,
    SERVO_SPEED, SERVO_TORQUE_LIMIT,
)
from real.twin.control import clamp_raw_delta, stream_sub_targets
from real.twin.mapping import FOLLOWER_CALIBRATION_PATH, JointMaps, load_joint_maps, rad_to_raw, raw_to_rad
from real.twin.servo_io import ServoBus
from src.control.units import max_raw_delta_per_step
from sysid.io import OUT_DIR, REPO_ROOT, write_log
from sysid.trajectories import SETTLE_S, SYSID_DT, SYSID_HZ, TRAJECTORIES

DEFAULT_XML = REPO_ROOT / "so101" / "scene.xml"
CONFIG_YAML = REPO_ROOT / "conf" / "config.yaml"
HOMING_S = 3.0
N_INTERP = max(1, int(round(INTERP_HZ / SYSID_HZ)))
SUB_DT = SYSID_DT / N_INTERP


def smooth_ramp(start: np.ndarray, end: np.ndarray, n_steps: int) -> np.ndarray:
    u = (1 - np.cos(np.linspace(0.0, np.pi, n_steps + 1)[1:])) / 2
    return start[None, :] + u[:, None] * (end - start)[None, :]


def stream(bus: ServoBus, targets: np.ndarray, jm: JointMaps, direction: np.ndarray,
           prev_raw: np.ndarray, execute: bool, max_raw_delta: int,
           log_pos: list[np.ndarray] | None) -> np.ndarray:
    """Send each target row at SYSID_DT period, optionally recording measured pos.

    Each tick is streamed as N_INTERP interpolated sub-targets (same shaping as
    ArmLoop.tick); stream_sub_targets paces the full SYSID_DT internally.
    Returns the last raw target written (for chaining)."""
    def write(raw: np.ndarray) -> None:
        if execute:
            bus.write_all(raw, SERVO_SPEED, SERVO_ACCEL)

    for i in range(len(targets)):
        target_raw = rad_to_raw(targets[i], jm, direction)
        target_raw = clamp_raw_delta(prev_raw, target_raw, max_raw_delta)
        stream_sub_targets(prev_raw, target_raw, N_INTERP, SUB_DT, write)
        prev_raw = target_raw

        raw = bus.read_all()
        if log_pos is not None:
            log_pos.append(raw_to_rad(raw, jm, direction))
    return prev_raw


class Stopped(Exception):
    """Operator cancellation between serial transactions."""


@dataclass
class Segment:
    name: str
    packets: np.ndarray
    first: int  # first recorded tick, after homing and settling


class DrivePath:
    def __init__(self, model, jm, action_scale, margin):
        self.model = model
        self.jm = jm
        self.data = mujoco.MjData(model)
        self.direction = np.ones(len(jm.items), dtype=np.int8)
        self.bias = load_calibration()
        self.compliance = load_compliance()
        self.address = jm.qposadr()
        self.limit = max_raw_delta_per_step(action_scale)
        self.low = jm.cal_min()
        self.high = jm.cal_max()
        self.margin = margin
        self.q_low = jm.xml_low()
        self.q_high = jm.xml_high()

    def decode(self, raw):
        return encoder_raw_to_true(self.model, self.data, self.jm, self.direction,
                                   raw, self.bias, self.compliance)

    def encode(self, q):
        if not np.all((q >= self.q_low) & (q <= self.q_high)):
            raise ValueError(f"Outside joint range: {q}")
        raw = true_to_encoder_raw(self.model, self.data, self.jm, self.direction,
                                   q, self.bias, self.compliance)
        return np.clip(raw, self.low + self.margin, self.high - self.margin).astype(int)

    def check(self, raw):
        from real.calib.calibrate_qpos import clears_observed_real_contacts

        if not np.all((raw >= self.low) & (raw <= self.high)):
            raise ValueError(f"Outside calibration: {raw}")
        q = self.decode(raw)
        if not np.all((q >= self.q_low) & (q <= self.q_high)):
            raise ValueError(f"Outside corrected joint limits: {raw} -> {q}")
        self.data.qpos[self.address] = q
        mujoco.mj_forward(self.model, self.data)
        if self.data.ncon or not clears_observed_real_contacts(q):
            raise ValueError(f"Contact along drive path: {raw} -> {q}")

    def prepare(self, start, names, should_stop):
        self.check(start)
        previous = start
        segments = []
        for name in [*names, "return"]:
            if should_stop():
                raise Stopped
            traj = None if name == "return" else TRAJECTORIES[name]
            goal = start if traj is None else self.encode(traj[0])
            packets = []

            def append(raw):
                if should_stop():
                    raise Stopped
                self.check(raw)
                packets.append(raw)

            def tick(raw):
                nonlocal previous
                target = clamp_raw_delta(previous, raw, self.limit)
                stream_sub_targets(previous, target, N_INTERP, 0, append)
                previous = target

            if not np.array_equal(previous, goal):
                n = round(HOMING_S * SYSID_HZ)
                for raw in smooth_ramp(previous, goal, n):
                    tick(np.rint(raw).astype(int))
                if not np.array_equal(previous, goal):
                    raise ValueError(f"Unable to reach start of {name} within homing ramp")
            for _ in range(round(SETTLE_S * SYSID_HZ)):
                tick(goal)
            first = len(packets) // N_INTERP
            if traj is not None:
                for q in traj:
                    tick(self.encode(q))
            segments.append(Segment(name, np.array(packets).reshape(-1, N_INTERP, len(start)), first))
        return segments


def play(bus, path, segments, config, accel, folder, should_stop):
    """Stream the preflight packets. Cancel before the next write on Stop."""
    limit = np.array(config["sysid"]["tracking_limit"])
    for index, segment in enumerate(segments, 1):
        print(f"[{index}/{len(segments)}] {segment.name}", flush=True)
        measured = []
        times = []
        deadline = time.monotonic()
        for i, block in enumerate(segment.packets):
            for target in block:
                if should_stop():
                    raise Stopped
                bus.write_all(target, SERVO_SPEED, accel)
                deadline = max(deadline + SUB_DT, time.monotonic())
                wait = deadline - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            raw = bus.read_all()
            sample = time.monotonic()
            error = np.abs(raw - block[-1])
            if np.any(error > limit):
                raise RuntimeError(f"{segment.name} tracking error {error} exceeds {limit}")
            if i == segment.first - 1 and np.max(error) > config["posture_tolerance"]:
                raise RuntimeError(f"{segment.name} failed to settle: {error} counts")
            if i >= segment.first:
                measured.append(raw)
                times.append(sample)
        if measured:
            commands = segment.packets[segment.first:, -1]
            np.savez(folder / f"{segment.name}.npz", command=commands, measured=measured,
                     t_s=np.array(times) - times[0])
            write_log(folder / f"{segment.name}.csv",
                      np.array([path.decode(raw) for raw in commands]),
                      np.array([path.decode(raw) for raw in measured]), SYSID_DT)


def record(bus, path, names, tuning, execute, should_stop):
    config = load_trials(REPO_ROOT)
    settings = config["lerobot"]
    tuned = tuning == "motion"
    accel = settings["acceleration"] if tuned else PROBE_ACCEL
    gains = [pan_gains(config)[1], *([settings["kp"]] * 5)] if tuned else list(PROBE_POSITION_KP)
    start = bus.read_all()
    print(f"Start raw {start}. P {gains}, acceleration {accel}, speed {SERVO_SPEED}", flush=True)
    segments = path.prepare(start, names, should_stop)
    duration = sum(len(s.packets) for s in segments) * SYSID_DT
    print(f"Checked {len(names)} trajectories and return. Planned duration {duration:.1f} s.", flush=True)
    if not execute:
        print("Read-only preview complete. No motion commands or settings sent.")
        return
    folder = OUT_DIR / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print(f"Recording in {folder}", flush=True)
    metadata = dict(trajectories=names, tuning=tuning, start_raw=start.tolist(),
                    position_kp=gains, accel=accel, speed=SERVO_SPEED,
                    torque_limit=SERVO_TORQUE_LIMIT, trial_settings=settings if tuned else None,
                    hz=SYSID_HZ, n_interp=N_INTERP, raw_limit=path.limit,
                    endpoint_margin=path.margin, bias=path.bias.tolist(),
                    compliance=path.compliance.tolist())
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    if np.max(np.abs(bus.read_all() - start)) > 2:
        raise RuntimeError("Arm moved during preflight. Retry when stationary.")
    if should_stop():
        raise Stopped
    bus.start_hold(start, PROBE_POSITION_KP, SERVO_POSITION_DEADZONE,
                   (SERVO_TORQUE_LIMIT,) * len(gains), SERVO_SPEED, PROBE_ACCEL, should_stop)
    if should_stop():
        raise Stopped
    temporary = (lerobot_tuning(bus, settings, should_stop, accel=accel, pan_kp=gains[0])
                 if tuned else nullcontext())
    with temporary:
        completed = False
        try:
            play(bus, path, segments, config, accel, folder, should_stop)
            completed = True
        finally:
            if not completed:
                bus.write_all(bus.read_all(), SERVO_SPEED, PROBE_ACCEL)
    (folder / "complete").touch()
    print("Returned to start. Probe baseline restored. Torque stays on.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--traj", choices=list(TRAJECTORIES))
    group.add_argument("--all", action="store_true")
    p.add_argument("--tuning", choices=("project", "motion"), default="project",
                   help="Motion matches the calibrated policy. Project is the historical comparison.")
    p.add_argument("--execute", action="store_true", help="Enable torque and move the arm.")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--xml", default=str(DEFAULT_XML))
    p.add_argument("--cal", default=str(FOLLOWER_CALIBRATION_PATH))
    args = p.parse_args()
    names = list(TRAJECTORIES) if args.all else [args.traj]
    model = mujoco.MjModel.from_xml_path(args.xml)
    jm = load_joint_maps(model, Path(args.cal))
    cfg = OmegaConf.load(CONFIG_YAML)
    path = DrivePath(model, jm, cfg.action_scale, cfg.motion_trials.sysid.endpoint_margin)
    stopped = False

    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    bus = ServoBus(args.port, jm.servo_ids())
    bus.connect()
    try:
        record(bus, path, names, args.tuning, args.execute, lambda: stopped)
    except Stopped:
        print("Stopped. No further trajectory or return. Torque was not released.")
        return 130
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
