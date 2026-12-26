"""Test whether seeing an initially missing item contributes to success.

The goal, layout, start side, fixed actor and gripper feedback are paired.
The negative control removes item locations only. Tray slots remain live.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .audit import evaluate
from .checks import load
from .commands import ITEMS
from .runs import CONFIRM_LAYOUT, jobs, write
from .sensors import PATCHES


def run(job):
    path, cfg, _ = job
    torch.set_num_threads(1)
    model = load(path, cfg)
    rows = []
    for condition in ("edge", "suppressed"):
        trace = []
        env = evaluate(model, CONFIRM_LAYOUT, 128, stress=condition, trace=trace)
        seen = np.stack([obs[env.row, env.item, 2] > 0 for *_, obs in trace])
        if seen[0].any() or (condition == "suppressed" and seen.any()):
            raise ValueError("Unexpected visible target")
        find = seen.any(0) & env.place
        first = seen.argmax(0)
        rows.append(
            {
                "scenario": condition,
                "n": int(env.place.sum()),
                "detected": int(find.sum()),
                "by_tick_6": int((find & (first <= 6)).sum()),
                "grasp": int(env.grasp[env.place].sum()),
                "wrong": int(env.wrong[env.place].sum()),
                "shove": int(env.disturbed[env.place].sum()),
                "win": int(env.win[env.place].sum()),
            }
        )
    write(path / "search.csv", rows)
    # Isolate item-color confusion from simple loss of pixels in the same view.
    patches = []
    for condition in PATCHES:
        env = evaluate(model, CONFIRM_LAYOUT, 128, stress=condition)
        for idx, item in enumerate(ITEMS):
            group = env.place & (env.item == idx)
            patches.append(
                {
                    "scenario": condition,
                    "item": item,
                    "n": int(group.sum()),
                    "grasp": int(env.grasp[group].sum()),
                    "wrong": int(env.wrong[group].sum()),
                    "win": int(env.win[group].sum()),
                }
            )
    write(path / "patch.csv", patches)
    return path.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(run, jobs("validation")):
            print(name, flush=True)
