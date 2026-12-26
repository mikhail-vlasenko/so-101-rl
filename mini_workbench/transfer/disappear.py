"""Closed-loop verification of memory when reacquisition is impossible."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import torch

from .audit import evaluate
from .checks import load
from .runs import HIDDEN_BLOCKS, jobs, layout_seed, write


def run(job):
    path, recipe, seed = job
    torch.set_num_threads(1)
    net = load(path, recipe)
    rows = []
    for scenario in ("clean", "vanish"):
        env = evaluate(net, layout_seed(seed), 128, stress=scenario)
        rows.append(
            {
                "scenario": scenario,
                "n": int(env.place.sum()),
                "lift": int(env.lift[env.place].sum()),
                "halfway": int(env.halfway.sum()),
                "opposite": int(env.opposite.sum()),
                "win": int(env.win[env.place].sum()),
            }
        )
    write(path / "vanish.csv", rows)
    return path.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="*", default=HIDDEN_BLOCKS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [job for block in args.blocks for job in jobs(block) if job[1].color]
        for name in pool.map(run, tasks):
            print(name, flush=True)
