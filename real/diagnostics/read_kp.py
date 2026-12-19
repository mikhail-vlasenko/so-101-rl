"""Read the live SO-101 tuning and status without changing torque."""

from __future__ import annotations

import argparse

from ..twin.mapping import JOINT_NAMES, JOINT_TO_SERVO
from ..twin.servo_io import (
    ADDR_MAX_ACCEL, ADDR_MAX_TORQUE, ADDR_OVERLOAD_TORQUE, ADDR_PROTECTION_CURRENT, ServoBus,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default="/dev/ttyACM0")
    args = p.parse_args()
    bus = ServoBus(args.port, [JOINT_TO_SERVO[name][0] for name in JOINT_NAMES])
    bus.connect()
    try:
        print("id joint           P   I   D  lock torque accel speed limit   pos  volts temp status max_acc max_torque protection_current overload")
        for sid, name in zip(bus.servo_ids, JOINT_NAMES):
            r = bus.read_registers(sid, 0, 66)
            max_acc, = bus.read_registers(sid, ADDR_MAX_ACCEL, 1)
            max_torque = int.from_bytes(r[ADDR_MAX_TORQUE:ADDR_MAX_TORQUE + 2], "little")
            current = int.from_bytes(r[ADDR_PROTECTION_CURRENT:ADDR_PROTECTION_CURRENT + 2], "little")
            speed = int.from_bytes(r[46:48], "little")
            limit = int.from_bytes(r[48:50], "little")
            pos = int.from_bytes(r[56:58], "little")
            print(f"{sid:2} {name:14} {r[21]:2} {r[23]:3} {r[22]:3} {r[55]:5} "
                  f"{r[40]:6} {r[41]:5} {speed:5} {limit:5} {pos:5} "
                  f"{r[62] / 10:6.1f} {r[63]:4} {r[65]:6} {max_acc:7} "
                  f"{max_torque:10} {current:18} {r[ADDR_OVERLOAD_TORQUE]:8}")
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
