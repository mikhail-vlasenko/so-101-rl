"""Generate an offline scene viewer. Use MUJOCO_GL=egl on a headless machine."""
import argparse
from pathlib import Path

from .viewer import gallery
from .world import LAYOUTS, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=24, help="First scene seed")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--layout", choices=LAYOUTS, help="Default cycles through all layouts")
    parser.add_argument("--output", type=Path, default=Path("outputs/workbench/index.html"))
    args = parser.parse_args()
    gallery(settings(), args.seed, args.count, args.layout, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
