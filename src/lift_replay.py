"""Matched unassisted wrist rollouts with independent action and environment RNGs."""
import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Reference weights beside their config.yaml")
    args = parser.parse_args()
    from src.evaluation.replay import audit

    audit(args.run, args.reference)
