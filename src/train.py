"""Train a wrist policy with TorchRL PPO from scratch or saved weights."""
import argparse
from pathlib import Path

from src.policy.settings import config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, help="directory for this run")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as lift.latency.enabled=false")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    from src.training.runner import train

    train(args.run, config(args.overrides))
