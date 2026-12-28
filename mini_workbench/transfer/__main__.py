"""Reproduce the full CPU study after caching frozen text features.

Run from the repository root. Each stage gets its own process so encoder and
worker memory do not accumulate. --resume reuses completed actor directories
from this revision. All frozen evaluations are always recomputed.
"""

import argparse
import os
import subprocess
import sys

from .archive import BLOCKS
from .commands import ROOT


def stage(module: str, *args: str):
    print(module, *args, flush=True)
    subprocess.run([sys.executable, "-m", f"mini_workbench.transfer.{module}", *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    workers = ("--workers", str(args.workers))
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    for cache in ("role", "extended", "command", "parse", "verbs"):
        if not (ROOT / f"{cache}.npz").is_file():
            raise FileNotFoundError("Build the phrases, parse and verbs caches before training")
    stage("camera")
    stage("roles", *workers)
    resume = ("--resume",) if args.resume else ()
    stage("runs", *BLOCKS, *workers, *resume)
    for module in ("checks", "probes"):
        stage(module, *BLOCKS, *workers)
    stage("disappear", *workers)
    for module in ("parse", "adapt"):
        stage(module, *workers)
        stage(module, "--confirm", *workers)
    for module in ("visibility", "search", "joint", "retention", "sustain", "verbs"):
        stage(module, *workers)
    stage("joint", "--integration", *workers)
    stage("joint", "--direct", *workers)
    stage("joint", "--timing", *workers)
    stage("archive")
    stage("replay")


if __name__ == "__main__":
    main()
