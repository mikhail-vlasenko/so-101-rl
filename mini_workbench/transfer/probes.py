"""Stress optics and cross sensor representations without any retraining."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

from .audit import CLEAN, OPTICS, evaluate
from .checks import load
from .runs import jobs, layout_seed, write


def run(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    rows = []
    if cfg.omit < 0:
        conditions = [(cfg.view, s) for s in (CLEAN, *OPTICS, "inertia")]
    else:
        conditions = [(v, CLEAN) for v in ("exact", "cropped", "wrist")]
    for view, stress in conditions:
        # Only the observation source changes. Weights and geometry stay fixed.
        net.recipe = replace(cfg, view=view)
        e = evaluate(net, layout_seed(seed), 128, stress=stress)
        cover = e.ids == cfg.omit if cfg.omit >= 0 else e.place
        rows.append(
            {
                "sensor": view,
                "scenario": stress,
                "n": int(cover.sum()),
                "grasp": int(e.grasp[cover].sum()),
                "wrong": int(e.wrong[cover].sum()),
                "halfway": int(e.halfway[cover].sum()),
                "over": int(e.over[cover].sum()),
                "win": int(e.win[cover].sum()),
            }
        )
    write(path / "probe.csv", rows)
    return path.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = []
    for block in args.blocks:
        for job in jobs(block):
            _, cfg, _ = job
            if (
                cfg.omit < 0
                and cfg.view in ("wrist", "pixels")
                or cfg.omit >= 0
                and cfg.fusion == "dual"
                and cfg.language == "bits"
            ):
                tasks.append(job)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(run, tasks):
            print(name, flush=True)
