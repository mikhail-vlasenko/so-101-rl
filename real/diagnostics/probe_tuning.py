"""Reversible LeRobot SO follower tuning for a single supervised probe.

Begin from the verified project hold. Never drop torque or unlock EEPROM.
Apply the acceleration ceiling before the requested acceleration. Roll back
in reverse order, even after a failed readback or interrupted setup. Keep
the arm's project torque cap and apply the lower gripper cap also in RAM.
"""

from contextlib import ExitStack, contextmanager

from real.twin.mapping import JOINT_NAMES
from real.twin.servo_io import (
    ADDR_MAX_ACCEL, ADDR_MAX_TORQUE, ADDR_OVERLOAD_TORQUE, ADDR_POSITION_KP,
    ADDR_PROTECTION_CURRENT, ADDR_TORQUE_LIMIT, ServoBus, scs,
)


@contextmanager
def lerobot_tuning(bus: ServoBus, settings: dict, should_stop, *, accel: int, pan_kp: int | None = None):
    grip = bus.servo_ids[JOINT_NAMES.index("gripper")]
    pan = bus.servo_ids[JOINT_NAMES.index("shoulder_pan")]
    for sid in bus.servo_ids:
        if bus.read_registers(sid, scs.SMS_STS_LOCK, 1) != [1]:
            raise RuntimeError(f"servo {sid} EEPROM is unlocked. Skipping tuning.")

    with ExitStack() as restore:
        def change(sid, addr, data, *, protection=False):
            previous = bus.read_registers(sid, addr, len(data))
            if previous == data:
                return
            if protection and int.from_bytes(previous, "little") < int.from_bytes(data, "little"):
                raise RuntimeError(f"servo {sid} already has a stricter limit at {addr}")
            # A write can succeed even when its response was lost.
            restore.callback(bus.write_checked, sid, addr, previous)
            bus.write_checked(sid, addr, data)

        torque = list(settings["gripper_torque"].to_bytes(2, "little"))
        change(grip, ADDR_TORQUE_LIMIT, torque, protection=True)
        change(grip, ADDR_MAX_TORQUE, torque, protection=True)
        change(grip, ADDR_PROTECTION_CURRENT,
               list(settings["protection_current"].to_bytes(2, "little")), protection=True)
        change(grip, ADDR_OVERLOAD_TORQUE, [settings["overload_torque"]], protection=True)
        for sid in bus.servo_ids:
            if should_stop():
                break
            change(sid, ADDR_MAX_ACCEL, [settings["acceleration"]])
            change(sid, scs.SMS_STS_ACC, [accel])
            gain = pan_kp if sid == pan and pan_kp is not None else settings["kp"]
            change(sid, ADDR_POSITION_KP, [gain, settings["kd"], settings["ki"]])
        yield
