"""Audit stored actors on withheld tasks, intervention pairs and controlled recall."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from .actor import Actor, Recipe, bank
from .audit import CLEAN, STRESS, evaluate, recall
from .commands import DEV, FINAL
from .desk import Desk
from .runs import CONFIRM_SEEDS, jobs, layout_seed, write


def load(path: Path, recipe: Recipe) -> Actor:
    net = Actor(recipe, bank(recipe).shape[-1])
    net.load_state_dict(torch.load(path / "actor.pt", map_location="cpu", weights_only=True))
    return net.eval()


def summaries(env: Desk, reference: Desk) -> list[dict]:
    rows = []
    for family, group in (("place", env.place), ("other", ~env.place)):
        affected = env.intervened & group
        baseline = reference.win & group
        rows.append(
            {
                "family": family,
                "n": int(group.sum()),
                "win": int(env.win[group].sum()),
                "first": int(((env.attempts <= 1) & env.win & group).sum()),
                "empty": int(env.empty[group].sum()),
                "wrong": int(env.wrong[group].sum()),
                "shove": int(env.disturbed[group].sum()),
                "affected": int(affected.sum()),
                "recovered": int(env.win[affected].sum()),
                "baseline": int(baseline.sum()),
                "lost": int((baseline & ~env.win).sum()),
                "gained": int((~reference.win & env.win & group).sum()),
            }
        )
    return rows


def audit(job: tuple[Path, Recipe, int]) -> str:
    torch.set_num_threads(1)
    path, cfg, seed = job
    model = load(path, cfg)
    final = seed in CONFIRM_SEEDS
    n = 128 if final else 64
    layout = layout_seed(seed)
    clean = evaluate(model, layout, n)
    rows = []
    forms = FINAL if final else (DEV,)
    scenarios = [(0, s) for s in (CLEAN, *STRESS)]
    if cfg.language != "bits":
        scenarios.extend((form, CLEAN) for form in forms)
    for form, stress in scenarios:
        env = clean if not form and stress == CLEAN else evaluate(model, layout, n, form, stress)
        for r in summaries(env, clean):
            rows.append({"form": form, "stress": stress, **r})
    write(path / "stress.csv", rows)
    if cfg.color and cfg.view == "wrist":
        memory = []
        for wait in (0, 4, 12, 24):
            correct, paired, mean = recall(model, layout, n, wait)
            memory.append(
                {
                    "wait": wait,
                    "pairs": n,
                    "correct": correct,
                    "both": paired,
                    "mean_dx": round(mean, 5),
                }
            )
        write(path / "memory.csv", memory)
    return path.name


def read(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="+")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    targets = [job for block in args.blocks for job in jobs(block) if job[1].omit < 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(audit, targets):
            print(msg, flush=True)
