"""Release all six joints only after mechanically supporting the arm.

Stop other serial clients first. This command never commands motion or parks.
"""

import argparse

from ..twin.mapping import JOINT_NAMES, JOINT_TO_SERVO
from ..twin.servo_io import ServoBus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--execute", action="store_true",
                        help="I have supported the arm. Release all six joints.")
    args = parser.parse_args()
    if not args.execute:
        print("Dry run. Support the arm before using --execute to release torque.")
        return
    bus = ServoBus(args.port, [JOINT_TO_SERVO[name][0] for name in JOINT_NAMES])
    bus.connect()
    bus.close(disable_torque=True)
    print("Torque disabled.")


if __name__ == "__main__":
    main()
