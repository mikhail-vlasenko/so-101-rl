"""Evaluate wrist policies with paired trials or a full lift audit."""
import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, help="directory for this run")
    parser.add_argument("--nominal", action="store_true",
                        help="evaluate the nominal workspace before the randomization ramp")
    parser.add_argument("--checkpoint", help="evaluate just one checkpoint in the run directory")
    parser.add_argument("--lift", choices=("policy", "recovery"),
                        help="run full lift episodes with or without empty-gripper recovery")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as lift.latency.enabled=false")
    args = parser.parse_args()
    from src.evaluation.runner import evaluate

    evaluate(args.run, args.overrides, args.checkpoint, args.lift, nominal=args.nominal)
