"""Servo motion diagnostic. Dry run reads the pose and checks the path.

The coordinated trial precomputes a fixed three-axis route through ArmLoop's
command limiter and the rollout interpolator. It records all three encoders,
with no checkpoint, camera feedback or online action selection.

Use --execute only with the bench clear and power cutoff in reach. Hold keeps
the measured starting targets. Sweep repeats a triangle for --duration.
Trial commands exactly one out/back cycle with endpoint dwells and returns
to the starting target. Named postures ease into a fixed lift, elbow and
wrist configuration before recording and return afterwards. Interruptions cancel both the test and any return.
Compare triangle and smooth at the same peak speed. Trial --tuning lerobot
temporarily applies SO follower gains, acceleration and gripper limits to
all phases. The arm torque cap and calibrated limits remain in force.
Ctrl-C stops the sequence and holds the measured pose. Torque stays on after
disconnect. Support the arm before using real.diagnostics.release_torque.

The encoder measures joint motion, not flex of the links or base. Watch a
different joint to measure its response to the moving joint. Rate visible
shake from 1 (still) to 5 (severe) on the panel’s Motion page.

    python -m scripts.shake_probe --mode trial --sweep-range 50 --sweep-raw-per-s 100
"""

from __future__ import annotations

import argparse
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from real.calib.calibration import load_calibration, load_compliance
from real.calib.compliance import encoder_raw_to_true
from real.diagnostics.probe_tuning import lerobot_tuning
from real.diagnostics.trial_config import (
    COORDINATED, COORDINATED_PROFILES, PROFILES, braking_fraction, coordinated_ranges,
    PROBE_ACCEL, PROBE_POSITION_KP, load_trials, pan_gains, pose_names,
)
from real.twin.constants import (
    INTERP_HZ,
    SERVO_TORQUE_LIMIT,
    SERVO_POSITION_DEADZONE,
    SERVO_SPEED,
)
from real.twin.mapping import FOLLOWER_CALIBRATION_PATH, JOINT_NAMES, load_joint_maps
from real.twin.servo_io import ServoBus
from src.control.units import raw_units_to_rad

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(config: dict) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--execute", action="store_true", help="Enable torque and run the probe.")
    p.add_argument("--tuning", choices=("project", "lerobot"), default="project",
                   help="Project is the historical baseline. LeRobot tuning is temporary and trial-only.")
    p.add_argument("--profile", choices=PROFILES, default="triangle",
                   help="Trial only. Smooth eases both ends. Soft stop eases arrivals. "
                        "Direct turns brake only at the final coordinated stop.")
    p.add_argument("--pose", choices=pose_names(config), default="current",
                   help="Trial only. Ease to this posture, sweep, then return to the start.")
    p.add_argument("--joint", default="shoulder_pan", choices=(*JOINT_NAMES, "coordinated"))
    p.add_argument("--mode", default="hold", choices=("hold", "sweep", "trial"))
    p.add_argument("--watch-joint", default=None, choices=JOINT_NAMES,
                   help="Sweep mode: record THIS joint while --joint is swept "
                        "(default: the swept joint itself). Sweeping lift/elbow "
                        "while watching shoulder_pan measures reaction-torque "
                        "rattle through the pan gear backlash.")
    p.add_argument("--duration", type=float, default=10.0,
                   help="Recording length in seconds (hold and sweep only).")
    p.add_argument("--kp", type=int, default=None,
                   help="Position-loop Kp for the probed servo "
                        "(default: value from constants.py).")
    p.add_argument("--pan-kp", type=int, help="Pan gain for LeRobot elbow, lift or coordinated trials.")
    p.add_argument("--deadzone", type=int, default=None,
                   help="Position-correction deadzone for the probed servo "
                        "(default: value from constants.py).")
    p.add_argument("--speed", type=int, default=SERVO_SPEED,
                   help="SyncWritePosEx speed argument for all writes.")
    p.add_argument("--accel", type=int, default=None,
                   help="SyncWritePosEx accel argument for all writes.")
    p.add_argument("--sweep-range", type=int, default=150,
                   help="Sweep mode: triangle amplitude in raw units around the "
                        "boot pose (150 ≈ 13°). Make sure the joint has clearance.")
    p.add_argument("--sweep-raw-per-s", type=float, default=100.0,
                   help="Sweep mode: target velocity in raw units/s "
                        "(100 ≈ 8.8°/s; the policy's typical pan speed is "
                        "~70 raw/s, its peak ~680 raw/s).")
    p.add_argument("--dwell-s", type=float, default=2.0,
                   help="Sweep mode: pause this long at each sweep extreme; the "
                        "summary reports the settled position error there "
                        "(gravity sag on loaded joints). 0 = plain triangle.")
    p.add_argument("--write-hz", type=float, default=INTERP_HZ,
                   help="Sweep mode: sub-target write rate (matches INTERP_HZ).")
    p.add_argument("--port", default="/dev/ttyACM0")
    args = p.parse_args()
    if args.profile == "direct_turns" and args.joint != "coordinated":
        p.error("Direct turns require a coordinated trial")
    if args.joint == "coordinated" and not (
            args.tuning == "lerobot" and args.pose in config["postures"]
            and args.profile in COORDINATED_PROFILES and args.watch_joint is None and args.dwell_s == 0
            and args.sweep_range == coordinated_ranges(config)[0]
            and args.sweep_raw_per_s == config["coordinated"]["speed"]
            and args.pan_kp == pan_gains(config)[1] and args.write_hz == INTERP_HZ):
        p.error("Coordinated trials require the configured guided route, gains, speed and named pose")
    if args.pan_kp is not None and (args.tuning != "lerobot" or args.joint not in (*config["followup_joints"], "coordinated")
                                    or args.pan_kp not in pan_gains(config)):
        p.error("--pan-kp requires a supported gain and a LeRobot elbow, lift or coordinated trial")
    if args.tuning == "lerobot":
        if args.mode != "trial" or args.deadzone is not None:
            p.error("LeRobot tuning requires trial mode without deadzone overrides")
        if args.kp is not None and (args.joint != "shoulder_pan" or args.kp not in pan_gains(config)):
            p.error(f"LeRobot gain comparisons require shoulder_pan and --kp in {pan_gains(config)}")
        if args.accel is None:
            args.accel = config["lerobot"]["acceleration"]
        elif args.accel != config["lerobot"]["acceleration"] and not (
                args.joint == "shoulder_pan" and args.accel == config["pan_comparison_accel"]):
            p.error("LeRobot acceleration override requires the configured pan comparison")
    elif args.accel is None:
        args.accel = PROBE_ACCEL
    if args.pose != "current" and args.mode != "trial":
        p.error("posture setup requires trial mode")
    if args.mode == "hold" and args.watch_joint is not None:
        p.error("--watch-joint requires sweep or trial")
    if args.profile != "triangle" and args.mode != "trial":
        p.error(f"--profile {args.profile} requires trial")
    args.stop_ramp_s = config["stop_ramp_s"] if args.profile in COORDINATED_PROFILES else 0.0
    args.center_hold_s = config["center_hold_s"]
    if not (0 < args.duration <= 120 and 0 <= args.dwell_s <= 10
            and 0 < args.sweep_range <= 500 and 0 < args.sweep_raw_per_s <= 700
            and 15 <= args.write_hz <= 250 and 0 < args.speed <= SERVO_SPEED
            and 1 <= args.accel <= 254):
        p.error("invalid duration, dwell, range, rate, speed or acceleration")
    if args.kp is not None and not 1 <= args.kp <= 32:
        p.error("--kp must be in [1,32]")
    if args.deadzone is not None and not 0 <= args.deadzone <= 16:
        p.error("--deadzone must be in [0,16]")
    return args


def center_for_pose(boot_raw, pose, config):
    center = boot_raw.copy()
    if pose == "open":
        center[JOINT_NAMES.index("elbow_flex")] += config["elbow_offset"]
    elif pose != "current":
        center[1:4] = config["postures"][pose]
    return center


def check_path(model, jm, boot_raw, joint_idx, amplitude, center, route=None):
    from real.calib.calibrate_qpos import verify_drive_safe

    data = mujoco.MjData(model)
    bias, compliance = load_calibration(), load_compliance()
    if route is None:
        delta = np.zeros_like(center)
        delta[joint_idx] = amplitude
        route = [center + delta, center - delta]
    poses = []
    for raw in (boot_raw, center, *route, center, boot_raw):
        if np.any(raw < jm.cal_min()) or np.any(raw > jm.cal_max()):
            raise ValueError(f"Outside calibration at target {raw}")
        q = encoder_raw_to_true(model, data, jm, np.ones(len(raw)), raw,
                                bias, compliance)
        if np.any(q < jm.xml_low()) or np.any(q > jm.xml_high()):
            raise ValueError(f"Outside joint range at target {raw}: {q}")
        poses.append(q)
    print(f"Start raw {boot_raw}, corrected degrees {np.degrees(poses[0]).round(1)}")
    verify_drive_safe(model, data, jm.qposadr(), model.site("gripperframe").id, poses)


def sweep_offset(t: float, amplitude: int, raw_per_s: float, dwell_s: float) -> int:
    """Triangle 0 -> +A -> -A -> 0 at slope raw_per_s, pausing dwell_s at each
    extreme so the steady-state (gravity-sag) tracking error can settle and be
    measured. dwell_s=0 gives a plain triangle."""
    ramp_quarter = amplitude / raw_per_s
    period = 4.0 * ramp_quarter + 2.0 * dwell_s
    u = t % period
    if u < ramp_quarter:                      # 0 -> +A
        return round(u * raw_per_s)
    u -= ramp_quarter
    if u < dwell_s:                           # dwell at +A
        return amplitude
    u -= dwell_s
    if u < 2.0 * ramp_quarter:                # +A -> -A
        return round(amplitude - u * raw_per_s)
    u -= 2.0 * ramp_quarter
    if u < dwell_s:                           # dwell at -A
        return -amplitude
    u -= dwell_s
    return round(-amplitude + u * raw_per_s)  # -A -> 0


def quarter_duration(amplitude, raw_per_s, profile):
    """Minimum jerk reaches 1.875 times the mean speed at mid-leg."""
    return amplitude / raw_per_s * (1.875 if profile == "smooth" else 1)


def ease(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def stage_pose(bus, start, end, speed, args, should_stop):
    """Same eased profile as the sweep. Pace individual writes without catch-up bursts."""
    distance = int(np.max(np.abs(end - start)))
    if not distance:
        return
    duration = quarter_duration(distance, speed, "smooth")
    steps = int(np.ceil(duration * args.write_hz))
    for i in range(1, steps + 1):
        if should_stop():
            return
        target = start + np.rint((end - start) * ease(i / steps)).astype(np.int64)
        bus.write_all(target, args.speed, args.accel)
        time.sleep(1 / args.write_hz)


def trial_legs(amplitude, raw_per_s, dwell_s, profile, stop_ramp_s):
    """Cruise at full speed until half a ramp's worth of travel remains.

    The ramp averages half speed, so it adds half its duration to each
    moving leg. Short manual moves may need a shorter ramp to fit.
    """
    legs = []
    for start, end in ((0, amplitude), (amplitude, amplitude),
                       (amplitude, -amplitude), (-amplitude, -amplitude), (-amplitude, 0)):
        if start == end:
            legs.append((start, end, dwell_s, 0.0))
            continue
        travel = quarter_duration(abs(end - start), raw_per_s, profile)
        ramp = min(stop_ramp_s, 2 * travel) if profile == "soft_stop" else 0.0
        legs.append((start, end, travel + ramp / 2, ramp))
    return legs


def trial_offset(t, legs, profile):
    for start, end, duration, ramp in legs:
        if t < duration:
            u = t / duration
            if profile == "smooth":
                u = ease(u)
            elif ramp:
                u = braking_fraction(t, duration, ramp)
            return round(start + (end - start) * u)
        t -= duration
    return 0


def record(bus, args, boot_raw, joint_idx, watch_idx, rows, should_stop):
    """Clamp delayed writes so the servo never has to catch up in one jump."""
    targets = boot_raw.copy()
    write_dt = 1.0 / args.write_hz
    max_step = int(np.ceil(args.sweep_raw_per_s * write_dt)) + 1
    duration = args.duration
    if args.mode == "trial":
        legs = trial_legs(args.sweep_range, args.sweep_raw_per_s, args.dwell_s,
                          args.profile, args.stop_ramp_s)
        duration = sum(leg[2] for leg in legs) + args.center_hold_s
    t0 = time.monotonic()
    next_write = 0.0
    while (t := time.monotonic() - t0) < duration:
        if should_stop():
            return
        if args.mode != "hold" and t >= next_write:
            if args.mode == "trial":
                offset = trial_offset(t, legs, args.profile)
            else:
                offset = sweep_offset(t, args.sweep_range, args.sweep_raw_per_s, args.dwell_s)
            want = boot_raw[joint_idx] + offset
            targets[joint_idx] += int(np.clip(want - targets[joint_idx], -max_step, max_step))
            bus.write_all(targets, args.speed, args.accel)
            next_write = t + write_dt
        pos, spd = bus.read_pos_speed(bus.servo_ids[watch_idx])
        rows.append((time.monotonic() - t0, int(targets[watch_idx]), pos, spd))
    if args.mode == "trial" and not np.array_equal(targets, boot_raw):
        raise RuntimeError("Probe missed the return target due to write delays")


def summarize(rows: list[tuple[float, int, int, int]]) -> None:
    if len(rows) < 3:
        print("Too few samples for analysis.")
        return
    t = np.array([r[0] for r in rows])
    target = np.array([r[1] for r in rows], dtype=np.float64)
    pos = np.array([r[2] for r in rows], dtype=np.float64)
    dt = float(np.median(np.diff(t)))
    rate = 1.0 / dt
    # Detrend with a 0.5 s moving average so slow sweep motion drops out and
    # only the oscillation remains.
    k = max(3, int(round(0.5 / dt)) | 1)
    if len(pos) < 3 * k:
        print(f"\nonly {len(rows)} samples — too short to analyze")
        return
    smooth = np.convolve(pos, np.ones(k) / k, mode="same")
    resid = (pos - smooth)[k:-k]
    err = pos - target
    print(f"\n{len(rows)} samples over {t[-1]:.1f} s  ->  {rate:.0f} Hz effective")
    print(f"tracking error:  mean {np.mean(err):+.1f} raw, rms {np.sqrt(np.mean(err**2)):.2f} raw")
    print(f"detrended motion (includes turns): rms {np.std(resid):.2f} raw, "
          f"p2p {np.ptp(resid):.1f} raw  (1 raw = 0.088°)")
    # Settled error: wherever the target sat still for >= 1 s (sweep dwells,
    # or the whole recording in hold mode), report how far the joint ended up
    # from it — steady-state sag the P-loop cannot close under load.
    run_start = 0
    settled = []
    for i in range(1, len(target) + 1):
        if i == len(target) or target[i] != target[run_start]:
            if t[i - 1] - t[run_start] >= 1.0:
                settled.append((target[run_start] - target[0], err[i - 1]))
            run_start = i
    if settled:
        lines = ", ".join(f"{e:+.0f} raw at offset {off:+.0f}" for off, e in settled)
        print(f"settled error:   {lines}")
    if len(resid) > 256:
        freqs = np.fft.rfftfreq(len(resid), dt)
        power = np.abs(np.fft.rfft(resid * np.hanning(len(resid)))) ** 2
        order = np.argsort(power[1:])[::-1][:3] + 1
        peaks = ", ".join(f"{freqs[i]:.1f} Hz" for i in order)
        print(f"dominant freqs:  {peaks}  (Nyquist {rate / 2:.0f} Hz)")


def main() -> int:
    config = load_trials(REPO_ROOT)
    args = parse_args(config)
    coordinated = args.joint == "coordinated"
    if coordinated:
        from real.diagnostics.coordinated import plan_route, record_route
    joint_idx = JOINT_NAMES.index(COORDINATED[0] if coordinated else args.joint)
    watch_name = args.watch_joint if args.watch_joint is not None else JOINT_NAMES[joint_idx]
    watch_idx = JOINT_NAMES.index(watch_name)
    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "so101/scene.xml"))
    jm = load_joint_maps(model, FOLLOWER_CALIBRATION_PATH)
    sid = jm.servo_ids()[joint_idx]

    kp = list(PROBE_POSITION_KP)
    lerobot = args.tuning == "lerobot"
    dz = list(SERVO_POSITION_DEADZONE)
    if args.kp is not None and not lerobot:
        kp[joint_idx] = args.kp
    if args.deadzone is not None:
        dz[joint_idx] = args.deadzone

    trial_kp = config["lerobot"]["kp"] if lerobot else kp[joint_idx]
    if args.kp is not None:
        trial_kp = args.kp
    hold_accel = PROBE_ACCEL if lerobot else args.accel
    pan_setting = "" if args.pan_kp is None else f"pan_kp={args.pan_kp} "
    watch = ",".join(COORDINATED) if coordinated else watch_name
    print(f"probe {args.joint} ({watch if coordinated else sid})  mode={args.mode}  {pan_setting}"
          f"tuning={args.tuning} kp={trial_kp} deadzone={dz[joint_idx]} "
          f"speed={args.speed} accel={args.accel}")
    amplitude = 0 if args.mode == "hold" else args.sweep_range
    print(f"Travel ±{np.degrees(raw_units_to_rad(amplitude)):.2f} degrees, "
          f"profile={args.profile}, watching {watch}")
    stopped = False

    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True

    # Finish any in-flight serial transaction before asking for a fresh pose.
    signal.signal(signal.SIGINT, stop)
    bus = ServoBus(args.port, jm.servo_ids())
    bus.connect()
    rows = []
    try:
        boot_raw = bus.read_all()
        center = center_for_pose(boot_raw, args.pose, config)
        route = plan_route(model, jm, bus, center, config, args.profile) if coordinated else None
        if route is not None:
            print(f"Coordinated route: {route.policy_hz:.2f} Hz policy, "
                  f"{1 / route.step_s:.2f} Hz packets, {len(route.packets)} writes, "
                  f"{len(route.packets) * route.step_s:.2f}s plus center hold")
        check_path(model, jm, boot_raw, joint_idx, amplitude, center,
                   route.packets if coordinated else None)
        print(f"Posture {args.pose}. Center raw {center}")
        if not args.execute:
            print("Dry run complete. No commands sent. Check physical clearance before --execute.")
            return 0
        if np.max(np.abs(bus.read_all() - boot_raw)) > 2:
            raise RuntimeError("Arm moved during preflight. Retry with arm stationary.")
        if stopped:
            print("Stopped before enabling torque.")
            return 0
        try:
            bus.start_hold(boot_raw, kp, dz, (SERVO_TORQUE_LIMIT,) * len(kp), args.speed, hold_accel,
                           should_stop=lambda: stopped)
            if stopped:
                print("Stopped during setup. Check torque status.")
                return 0
            print("Torque on. After this run the arm stays powered.", flush=True)
            pan_kp = args.kp if args.joint == "shoulder_pan" else args.pan_kp
            tuning = (lerobot_tuning(bus, config["lerobot"], lambda: stopped,
                                     accel=args.accel, pan_kp=pan_kp)
                      if lerobot else nullcontext())
            with tuning:
                if stopped:
                    print("Stopped during setup.", flush=True)
                    return 0
                print(f"Verified {args.tuning} settings", flush=True)
                try:
                    print("Setting posture", flush=True)
                    stage_pose(bus, boot_raw, center, config["posture_speed"], args, lambda: stopped)
                    until = time.monotonic() + 0.5
                    while not stopped and time.monotonic() < until:
                        time.sleep(0.005)
                    if not stopped:
                        measured = bus.read_all()
                        if np.max(np.abs(measured - center)) > config["posture_tolerance"]:
                            stopped = True
                            raise RuntimeError(f"Posture did not settle. Expected {center}, measured {measured}")
                        print("Recording", flush=True)
                        if coordinated:
                            completed = False
                            try:
                                completed = record_route(bus, route, args, rows, lambda: stopped)
                            finally:
                                if not completed:
                                    stopped = True
                            if not stopped and np.max(np.abs(bus.read_all() - center)) > config["posture_tolerance"]:
                                print("Stopped. Center did not settle. Skipping return.", flush=True)
                                stopped = True
                        else:
                            record(bus, args, center, joint_idx, watch_idx, rows, lambda: stopped)
                        if not stopped:
                            print("Returning to start", flush=True)
                            stage_pose(bus, center, boot_raw, config["posture_speed"], args, lambda: stopped)
                finally:
                    if stopped:
                        bus.write_all(bus.read_all(), args.speed, hold_accel)
                        print("Stopped. Hold command sent.", flush=True)
            if lerobot:
                print("Probe baseline restored and verified.", flush=True)
        finally:
            if args.kp is not None and not lerobot:
                bus.set_position_kp(PROBE_POSITION_KP)
            if args.deadzone is not None:
                bus.set_position_deadzone(SERVO_POSITION_DEADZONE)
    finally:
        bus.close()

    if not rows:
        return 0 if stopped else 1
    tag = args.joint if watch_idx == joint_idx else f"{args.joint}_watch_{watch_name}"
    out = REPO_ROOT / "rollouts" / f"probe_{tag}_{args.mode}_{int(time.time())}.csv"
    out.parent.mkdir(exist_ok=True)
    pending = out.with_suffix(".partial")
    with open(pending, "x") as f:
        route_meta = (f"policy_hz={route.policy_hz} packet_hz={1/route.step_s} "
                      if coordinated else "")
        f.write(f"# joint={args.joint} watch={watch} mode={args.mode} {route_meta}"
                f"pose={args.pose} tuning={args.tuning} kp={trial_kp} {pan_setting}deadzone={dz[joint_idx]} speed={args.speed} "
                f"accel={args.accel} sweep_range={amplitude} profile={args.profile} "
                f"stop_ramp_s={args.stop_ramp_s} center_hold_s={args.center_hold_s} "
                f"sweep_raw_per_s={args.sweep_raw_per_s} write_hz={args.write_hz} "
                f"center_raw={','.join(map(str, center))} measured_raw={','.join(map(str, measured))} "
                f"dwell_s={args.dwell_s} stopped={int(stopped)} boot_raw={','.join(map(str, boot_raw))}\n")
        if coordinated:
            fields = [f"{joint}_{kind}_raw" for kind in ("target", "pos") for joint in COORDINATED]
            f.write("t_s," + ",".join(fields) + "\n")
        else:
            f.write("t_s,target_raw,pos_raw,speed_raw\n")
        for r in rows:
            f.write(f"{r[0]:.6f}," + ",".join(map(str, r[1:])) + "\n")
    pending.rename(out)
    print(f"saved {out}")
    if not coordinated:
        summarize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
