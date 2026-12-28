"""Intervene on the camera of frozen, omission-trained controllers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

from .audit import evaluate
from .checks import load
from .runs import CONFIRM_LAYOUT, jobs, write


def run(job):
    path, cfg, _ = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    rows = []
    for name, sensor, stress, zoom in (
        ("narrow", "wrist", "clean", 0.8),
        ("wide", "wrist", "clean", 1.2),
        ("items revealed", "cropped", "objects", 1.0),
        ("trays revealed", "cropped", "destinations", 1.0),
    ):
        net.recipe = replace(cfg, view=sensor)
        env = evaluate(net, CONFIRM_LAYOUT, 128, stress=stress, only=cfg.omit, zoom=zoom)
        rows.append(
            {
                "scenario": name,
                "n": env.n,
                "grasp": int(env.grasp.sum()),
                "halfway": int(env.halfway.sum()),
                "over": int(env.over.sum()),
                "win": int(env.win.sum()),
            }
        )
    write(path / "visibility.csv", rows)
    return path.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [
        j
        for block in ("confirm", "optics")
        for j in jobs(block)
        if j[1].omit >= 0 and j[1].fusion == "dual" and j[1].language == "bits"
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(run, tasks):
            print(name, flush=True)
