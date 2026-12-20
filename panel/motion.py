"""Review completed one-cycle shake probes and store visual ratings by CSV.

The encoder can reveal joint tracking error and motion after a stop. A
flexing link or vibrating mount can still look bad when the encoder is quiet.
Keep the operator's score separate from both measurements.
"""

import re
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from panel.registry import REPO_ROOT
from panel.trial_plan import CONFIG, Observation, Sweep, recommend
from real.diagnostics.trial_config import COORDINATED, coordinated_ranges
from real.twin.constants import INTERP_HZ, PACKETS_PER_TICK
from src.control.units import raw_units_to_rad

router = APIRouter()
ROOT = REPO_ROOT / "rollouts"
TRIAL = re.compile(r"probe_(shoulder_pan|shoulder_lift|elbow_flex|wrist_flex|wrist_roll|coordinated)_trial_[0-9]+\.csv")


class Rating(BaseModel):
    score: int = Field(strict=True, ge=1, le=5)


def observation(path: Path) -> Observation:
    with path.open() as f:
        meta = dict(item.split("=", 1) for item in f.readline().removeprefix("# ").split())
    # Early probes always ran from the current posture.
    joint = TRIAL.fullmatch(path.name).group(1)
    sweep = Sweep(joint, meta["pose"] if "pose" in meta else "current",
                  int(meta["sweep_range"]), int(float(meta["sweep_raw_per_s"])),
                  meta["profile"], int(meta["accel"]), meta["tuning"] if "tuning" in meta else "project")
    if int(meta["kp"]) != sweep.gain:
        sweep = replace(sweep, kp=int(meta["kp"]))
    if "pan_kp" in meta:
        sweep = replace(sweep, pan_kp=int(meta["pan_kp"]))
    rating = path.with_suffix(".rating.json")
    score = Rating.model_validate_json(rating.read_text()).score if rating.exists() else None
    packets = None
    if joint == "coordinated" and "packet_hz" in meta:
        packets = round(float(meta["packet_hz"]) / float(meta["policy_hz"]))
    return Observation(sweep, score, bool(int(meta["stopped"])), packets)


def review(path: Path, trace: bool) -> dict:
    obs = observation(path)
    with path.open() as f:
        meta = dict(item.split("=", 1) for item in f.readline().removeprefix("# ").split())
        columns = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2).T
    if obs.sweep.joint != "coordinated":
        t, command, position, _ = columns
        return channel_review(path, obs, meta, t, command, position, trace)

    # One timestamp and one visual rating cover all three joints. Compute
    # stop metrics from the shared last center hold only, never a reversal.
    t = columns[0]
    commands, positions = np.split(columns[1:], 2)
    moving = np.flatnonzero(np.any(commands != commands[:, :1], axis=0))
    final = int(moving[-1] + 1) if len(moving) else len(t)
    channels = {}
    for name, command, position in zip(COORDINATED, commands, positions, strict=True):
        channel = channel_review(path, obs, meta, t, command, position, trace, final)
        channel["kp"] = obs.sweep.pan_kp if name == "shoulder_pan" else obs.sweep.gain
        channel["amplitude"] = float(np.degrees(raw_units_to_rad(np.max(abs(command - command[0])))))
        channels[name] = channel
    result = {key: channels["shoulder_pan"][key] for key in
              ("file", "joint", "pose", "profile", "tuning", "pan_kp", "accel", "stopped", "speed", "score")}
    result["channels"] = channels
    result["packets_per_tick"] = obs.packets_per_tick
    # One timestamp per completed write + read. Report achieved cadence
    # separately from the planned packet count, including any USB stalls.
    result["sample_hz"] = (len(t) - 1) / float(t[-1] - t[0]) if t[-1] > t[0] else None
    result["max_gap_ms"] = float(np.diff(t).max() * 1000) if len(t) > 1 else None
    return result


def channel_review(path, obs, meta, t, command, position, trace, final=None):
    # Compare identical time windows on the two endpoint dwells. Exclude the
    # leading 300 ms of braking, and never pool offsets between the two stops.
    angle = np.degrees(raw_units_to_rad(position - command[0]))
    target = np.degrees(raw_units_to_rad(command - command[0]))
    # Average over 100 ms so one-count jumps at the USB read rate don't
    # masquerade as high joint speeds. Use the actual sample timestamps.
    end = t[t >= t[0] + 0.1]
    peak_speed = None
    if len(end):
        delta = np.interp(end, t, angle) - np.interp(end - 0.1, t, angle)
        peak_speed = float(np.max(np.abs(delta)) / 0.1)
    spans, stop_errors, overshoots, settle_ms, late_spans = [], [], [], [], []
    for sign in ((-1, 1, 0) if final is None else (0,)):
        held = command == command[0] + sign * obs.sweep.amplitude
        if sign == 0:
            # The sweep also crosses the center on the way to the far end.
            # Only the final contiguous hold belongs to the third stop.
            away = np.flatnonzero(~held)
            if not len(away) or obs.stopped:
                continue
            held[:away[-1] + 1 if final is None else final] = False
        times = t[held]
        if len(times) and times[-1] - times[0] >= 0.9:
            dt = times - times[0]
            late = (dt >= 0.5) & (dt <= 0.9)
            if np.count_nonzero(late) >= 2:
                late_spans.append(float(np.ptp(angle[held][late])))
            if sign == 0 and final is None:
                continue
            window = (dt >= 0.3) & (dt <= 0.9)
            if np.count_nonzero(window) < 2:
                continue
            spans.append(float(np.ptp(angle[held][window])))
            stop_errors.append(float(abs(angle[held][0] - target[held][0])))
            # Gravity and friction can leave a static offset. Measure overshoot
            # relative to where the joint settled, independently of that bias.
            pos = position[held]
            residual = pos - np.median(pos[dt >= dt[-1] - 0.2])
            direction = sign if final is None else np.sign(command[0] - command[away[-1]])
            overshoots.append(float(np.degrees(raw_units_to_rad(max(0, max(direction * residual))))))
            outside = np.flatnonzero(np.abs(residual) > 2)
            if not len(outside):
                settle_ms.append(0)
            elif outside[-1] + 1 < len(dt):
                settle_ms.append(round(1000 * dt[outside[-1] + 1]))
    stops = 2 if final is None else 1
    result = dict(file=path.name, joint=obs.sweep.joint, pose=obs.sweep.pose, profile=meta["profile"], kp=int(meta["kp"]),
                  tuning=obs.sweep.tuning, pan_kp=obs.sweep.pan_kp,
                  accel=int(meta["accel"]), stopped=bool(int(meta["stopped"])),
                  speed=float(np.degrees(raw_units_to_rad(float(meta["sweep_raw_per_s"])))),
                  encoder_speed=peak_speed,
                  amplitude=float(np.degrees(raw_units_to_rad(int(meta["sweep_range"])))),
                  error=float(np.sqrt(np.mean((angle - target)**2))),
                  wobble=max(spans) if len(spans) == stops else None,
                  late_motion=max(late_spans) if len(late_spans) == (3 if final is None else 1) else None,
                  stop_error=max(stop_errors) if len(stop_errors) == stops else None,
                  overshoot=max(overshoots) if len(overshoots) == stops else None,
                  settle_ms=max(settle_ms) if len(settle_ms) == stops else None,
                  score=obs.score)
    if trace:
        indices = np.linspace(0, len(t)-1, min(600, len(t)), dtype=int)
        result["trace"] = np.column_stack((t, target, angle))[indices].round(4).tolist()
    return result


def recordings():
    return sorted((p for p in ROOT.glob("probe_*_trial_*.csv")
                   if TRIAL.fullmatch(p.name) and not p.is_symlink()),
                  key=lambda p: int(p.stem.rsplit("_", 1)[1]), reverse=True)


@router.get("/api/motion/plan")
def plan(tuning: Literal["project", "lerobot"] = "project"):
    files = recordings()
    history = [observation(p) for p in files]
    sweep, reason = recommend(history, tuning)
    comparisons = {}
    for trial in history:
        if trial.stopped or trial.score is None:
            continue
        s = trial.sweep
        key = (s.tuning, s.joint, s.amplitude, s.speed, s.profile, s.accel, s.gain, s.pan_kp,
               trial.packets_per_tick)
        row = comparisons.setdefault(key, {"values": s.arguments(), "gain": s.gain, "scores": {},
                                            "packets_per_tick": trial.packets_per_tick})
        row["scores"].setdefault(s.pose, trial.score)
    return {"values": sweep.arguments() if sweep else None, "reason": reason,
            "ranges": coordinated_ranges(CONFIG), "turns": len(CONFIG["coordinated"]["waypoints"]) - 1,
            "hold_s": CONFIG["center_hold_s"], "packets_per_tick": PACKETS_PER_TICK,
            "packet_hz": INTERP_HZ,
            "comparisons": list(comparisons.values()), "poses": list(CONFIG["postures"])}


@router.get("/api/motion")
def trials():
    files = recordings()
    return [review(path, i == 0) for i, path in enumerate(files[:12])]


@router.post("/api/motion/{filename}/rate")
def rate(filename: str, rating: Rating):
    path = ROOT / filename
    if not TRIAL.fullmatch(filename) or not path.is_file() or path.is_symlink():
        raise HTTPException(404, "Unknown motion trial")
    out = path.with_suffix(".rating.json")
    if out.is_symlink():
        raise HTTPException(400, "Invalid rating path")
    out.write_text(rating.model_dump_json() + "\n")
    return rating
