"""Shared motion probe settings, including the legacy relative elbow pose."""

from pathlib import Path

import yaml

from real.twin.mapping import JOINT_NAMES

# Reference condition for the existing supervised sweeps and the initial hold
# before applying temporary trial registers. Keep recorded comparisons stable.
PROBE_ACCEL = 40
PROBE_POSITION_KP = (8, 24, 32, 32, 32, 8)

COORDINATED_PROFILES = ("soft_stop", "direct_turns")
PROFILES = ("triangle", "smooth", *COORDINATED_PROFILES)
COORDINATED = ("shoulder_pan", "shoulder_lift", "elbow_flex")


def coordinated_ranges(config: dict) -> list[int]:
    return [max(map(abs, axis)) for axis in zip(*config["coordinated"]["waypoints"], strict=True)]


def braking_fraction(t: float, duration: float, ramp: float) -> float:
    """Integrate velocity 1 - 3x² + 2x³ with zero acceleration at both ends."""
    x = max(0.0, (t - (duration - ramp)) / ramp)
    return (t - ramp * x**3 * (1 - 0.5 * x)) / (duration - ramp / 2)


def load_trials(root: Path) -> dict:
    return yaml.safe_load((root / "conf/config.yaml").read_text())["motion_trials"]


def pose_names(config: dict) -> tuple[str, ...]:
    return ("current", "open", *config["postures"])


def pan_gains(config: dict) -> tuple[int, int, int]:
    """Bracket the two measured settings, then compare their midpoint."""
    project = PROBE_POSITION_KP[JOINT_NAMES.index("shoulder_pan")]
    lerobot = config["lerobot"]["kp"]
    return project, (project + lerobot) // 2, lerobot
