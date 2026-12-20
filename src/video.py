"""Render held-out trajectories offline. Only the bottom RGB feeds the policy."""
import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    from src.evaluation.video import render

    render(args.folder)
