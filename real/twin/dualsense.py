"""Shared Linux DualSense discovery and normalized analog inputs."""
from evdev import InputDevice, list_devices

# DualSense via hid-playstation reports sticks as unsigned bytes 0..255
# centered at ~128, NOT signed shorts. Normalize as (v - center) / half.
STICK_CENTER = 128.0
STICK_HALF = 127.0
TRIG_FULL = 255.0      # ABS_Z/RZ range 0..255
STICK_DEADZONE = 0.12
TRIG_DEADZONE = 0.05


def find_dualsense() -> InputDevice | None:
    for path in list_devices():
        dev = InputDevice(path)
        name = dev.name.lower()
        if "dualsense" in name and "touchpad" not in name and "motion" not in name:
            return dev
        dev.close()
    return None


def _deadzone(v: float, dz: float) -> float:
    if abs(v) < dz:
        return 0.0
    sign = 1.0 if v > 0 else -1.0
    return sign * (abs(v) - dz) / (1.0 - dz)


def stick(value: int) -> float:
    return _deadzone(max(-1., (value - STICK_CENTER) / STICK_HALF), STICK_DEADZONE)


def trigger(value: int) -> float:
    return _deadzone(max(0., value / TRIG_FULL), TRIG_DEADZONE)
