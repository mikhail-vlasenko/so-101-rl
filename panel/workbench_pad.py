"""Sample the desktop DualSense without grabbing it or dispatching twin actions."""
import errno
import time

from evdev import ecodes as key

from real.twin.dualsense import find_dualsense, stick, trigger
from src.workbench.teleop import Command


def read_pad(device):
    buttons = device.active_keys()
    return Command(
        right=stick(device.absinfo(key.ABS_X).value),
        forward=-stick(device.absinfo(key.ABS_Y).value),
        up=-stick(device.absinfo(key.ABS_RY).value),
        roll=stick(device.absinfo(key.ABS_RX).value),
        pitch=int(key.BTN_TR in buttons)-int(key.BTN_TL in buttons),
        grip=trigger(device.absinfo(key.ABS_Z).value)-trigger(device.absinfo(key.ABS_RZ).value),
        fine=key.BTN_SOUTH in buttons,
        vertical=device.absinfo(key.ABS_HAT0Y).value < 0,
    )


class Pad:
    def __init__(self):
        self.device = None
        self.retry = 0.

    def close(self):
        if self.device is not None:
            self.device.close()
            self.device = None

    def sample(self):
        if self.device is None and time.monotonic() >= self.retry:
            self.retry = time.monotonic()+1.
            self.device = find_dualsense()
        if self.device is None:
            return Command()
        try:
            return read_pad(self.device)
        except OSError as exc:
            if exc.errno != errno.ENODEV:
                raise
            self.close()
            return Command()
