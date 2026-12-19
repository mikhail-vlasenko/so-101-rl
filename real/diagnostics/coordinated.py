"""Plan a scripted train of reversals in policy time and log all moving axes.

Precompute the exact packets so clearance checks cover the actual shaped
commands. Direct turns omit anticipatory braking at intermediate waypoints
only. Both profiles brake on the return to center.
Playback never skips a packet to make up lost time.
"""

from dataclasses import dataclass
import time

import numpy as np

from real.calib.calibration import load_calibration, load_compliance
from real.diagnostics.trial_config import (
    COORDINATED, COORDINATED_PROFILES, braking_fraction, coordinated_ranges,
)
from real.rollout.rollout_common import ArmLoop, load_env_cfg
from real.twin.constants import INTERP_HZ, PACKETS_PER_TICK
from real.twin.control import stream_sub_targets
from real.twin.mapping import JOINT_NAMES
from src.units import SERVO_DEADZONE_RAW


@dataclass(frozen=True)
class Route:
    packets: np.ndarray
    step_s: float
    policy_hz: float
    tracking_limit: np.ndarray


def plan_route(model, jm, bus, center, config, profile):
    if profile not in COORDINATED_PROFILES:
        raise ValueError(f"Unknown coordinated profile: {profile}")
    env, history, _, _ = load_env_cfg("lift")
    loop = ArmLoop(model, env["n_substeps"], jm, bus, env["action_scale"], history,
                   False, 1.0, 1.0, INTERP_HZ, load_calibration(), load_compliance())
    if loop.n_interp != PACKETS_PER_TICK or loop.n_interp != loop.n_substeps:
        raise ValueError("Coordinated trial packet count disagrees with the policy and simulation")
    settings = config["coordinated"]
    axes = [JOINT_NAMES.index(name) for name in COORDINATED]
    limits = np.array(coordinated_ranges(config))
    start = center.copy()
    previous = center.copy()
    packets = []
    # Carry fractional tick time through reversals to avoid unintended dwells.
    elapsed = 0.0
    tick = loop.control_dt
    waypoints = settings["waypoints"]
    for leg, offsets in enumerate(waypoints, start=1):
        end = center.copy()
        end[axes] += offsets
        travel = np.max(np.abs(end - start)) / settings["speed"]
        if travel <= 0:
            raise ValueError("Repeated coordinated waypoint")
        brake = profile == "soft_stop" or leg == len(waypoints)
        ramp = min(config["stop_ramp_s"], 2 * travel) if brake else 0.0
        duration = travel + ramp / 2
        while tick <= elapsed + duration:
            t = tick - elapsed
            fraction = braking_fraction(t, duration, ramp) if brake else t / duration
            desired = start + np.rint((end - start) * fraction).astype(np.int64)
            target = loop.scripted_target(previous, desired)
            # Compensation for gravity can otherwise nudge a stationary wrist.
            target[3:] = center[3:]
            if np.any(np.abs(target[axes] - center[axes]) > limits):
                raise ValueError(f"Shaped target exceeded coordinated envelope: {target}")
            stream_sub_targets(previous, target, loop.n_interp, 0, packets.append)
            previous = target
            tick += loop.control_dt
        elapsed += duration
        start = end
    if not np.array_equal(start, center) or np.max(np.abs(previous - center)) > SERVO_DEADZONE_RAW:
        raise ValueError(f"Coordinated route missed center: {previous - center}")
    stream_sub_targets(previous, center, loop.n_interp, 0, packets.append)
    return Route(np.array(packets), loop.sub_dt, loop.control_hz, np.array(settings["tracking_limit"]))


def record_route(bus, route, args, rows, should_stop):
    """Return False on Stop or excessive tracking error. Caller holds on exit."""
    center = route.packets[-1]
    started = time.monotonic()
    count = len(route.packets)
    hold_steps = int(np.ceil(args.center_hold_s / route.step_s))
    deadline = started
    for i in range(count + hold_steps + 1):
        if should_stop():
            return False
        target = center if i == 0 or i > count else route.packets[i - 1]
        bus.write_all(target, args.speed, args.accel)
        measured = bus.read_all()
        now = time.monotonic()
        rows.append((now - started, *target[:3], *measured[:3]))
        error = np.abs(measured[:3] - target[:3])
        if np.any(error > route.tracking_limit):
            print(f"Stopped. Tracking error {error} exceeds {route.tracking_limit} counts.", flush=True)
            return False
        deadline = max(deadline + route.step_s, now)
        if deadline > now:
            time.sleep(deadline - now)
    return True
