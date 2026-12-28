"""Run one local experiment block. All checkpoints and raw metrics stay under outputs."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .actor import Recipe
from .audit import evaluate
from .commands import COMMANDS, OMISSIONS, ROOT
from .desk import Desk
from .learn import train

DEV_SEEDS = (11, 12, 13, 14, 15)
CONFIRM_SEEDS = (81, 82, 83, 84, 85)
HIDDEN_BLOCKS = ("ladder", "overview", "trays", "footprint", "history", "recovery", "validation")
INTEGRATION_SEEDS = (201, 202, 203, 204, 205)
DEV_LAYOUT = 606
CONFIRM_LAYOUT = 9031
ROUNDS = 16
UPDATES = 100
WORLDS = 384


def layout_seed(seed: int) -> int:
    if seed in DEV_SEEDS:
        return DEV_LAYOUT
    if seed in CONFIRM_SEEDS:
        return CONFIRM_LAYOUT
    if seed in INTEGRATION_SEEDS:
        return 19121
    raise ValueError(seed)


def grid(block: str) -> list[Recipe]:
    if block == "state":
        return [Recipe(fusion=f, omit=o) for f, o in product(("late", "dual"), (-1, *OMISSIONS))]
    if block == "language":
        return [
            Recipe(language=lang, omit=o)
            for lang, o in product(("minilm", "bge"), (-1, *OMISSIONS))
        ]
    if block == "ladder":
        return [Recipe(view=v) for v in ("noisy", "full", "wrist")] + [
            Recipe(view="wrist", color=True, memory=m) for m in ("none", "stack", "gru", "map")
        ]
    if block == "camera":
        return [
            Recipe(view="wrist", fusion=f, omit=o)
            for f, o in product(("late", "dual"), (-1, *OMISSIONS))
            if not (f == "dual" and o == -1)
        ]
    if block == "fusion":
        return [Recipe(view="wrist", fusion=f) for f in ("object", "film", "attention", "roles")]
    if block == "grounded":
        return [
            Recipe(view="wrist", fusion="roles", language=l, omit=o)
            for l, o in product(("bits", "minilm"), (-1, *OMISSIONS))
            if l != "bits" or o != -1
        ]
    if block == "recovery":
        return [
            Recipe(
                view="wrist",
                fusion="roles",
                language="minilm",
                color=True,
                memory=m,
                disturb=d,
                auxiliary=a,
            )
            for m, d, a in product(("gru", "map"), (False, True), (False, True))
        ]
    if block == "overview":
        return [
            Recipe(view="wrist", color=True, memory=m, overview=o)
            for m, o in product(("gru", "map"), ("wide", "hide"))
        ]
    if block == "pixels":
        return [Recipe(view="pixels", color=True, segment=s) for s in (False, True)]
    if block == "trays":
        return [
            Recipe(view="wrist", color=True, memory="trays", overview=o)
            for o in ("none", "wide", "hide")
        ]
    if block == "crop":
        return [Recipe(view="cropped", omit=o) for o in (-1, *OMISSIONS)]
    if block == "direct":
        return [
            Recipe(view="wrist", language=l, omit=o)
            for l, o in product(("minilm", "bge"), (-1, *OMISSIONS))
        ]
    if block == "footprint":
        return [
            Recipe(view="wrist", color=True, memory=m, footprint=True, overview=o)
            for m, o in product(("gru", "trays"), ("none", "hide"))
        ]
    if block == "timing":
        return [
            Recipe(view="wrist", fusion="roles", disturb=True, auxiliary=True, timing=True, omit=o)
            for o in OMISSIONS
        ]
    if block == "integration":
        return [
            Recipe(view="wrist", fusion="roles", disturb=d, auxiliary=a, omit=o)
            for d, a in ((False, False), (True, False), (True, True))
            for o in OMISSIONS
        ]
    if block == "validation":
        return [
            Recipe(
                view="wrist",
                color=True,
                fusion="roles",
                language="minilm",
                disturb=d,
                auxiliary=a,
                mastery=g,
            )
            for d, g in ((False, False), (True, False), (True, True))
            for a in (False, True)
        ] + [
            Recipe(
                view="wrist",
                color=True,
                fusion="roles",
                language="minilm",
                memory="map",
                disturb=True,
                auxiliary=True,
            )
        ]
    if block == "history":
        return [
            Recipe(view="wrist", color=True, memory="transformer", overview=o)
            for o in ("none", "wide", "hide")
        ]
    if block == "optics":
        return [
            Recipe(view="wrist", language=l, omit=o, lens=l == "bits")
            for l in ("bits", "bge")
            for o in (-1, *OMISSIONS)
        ]
    if block == "confirm":
        families = (("dual", "bits"), ("roles", "bits"), ("dual", "minilm"))
        return [
            Recipe(view="wrist", fusion=f, language=l, omit=o)
            for f, l in families
            for o in (-1, *OMISSIONS)
        ]
    raise ValueError(block)


def counts(env: Desk) -> list[dict]:
    """Split every task by starting range, preserving the individual milestones."""
    records = []
    far = env.start_xy[:, 1] > 0
    events = {
        "win": env.win,
        "first_win": env.win & (env.attempts <= 1),
        "grasp": env.grasp,
        "lift": env.lift,
        "halfway": env.halfway,
        "opposite": env.opposite,
        "center": env.center,
        "over": env.over,
        "released": env.released,
        "wrong": env.wrong,
        "shove": env.disturbed,
        "empty": env.empty,
        "retry_win": env.win & env.empty,
        "affected": env.intervened,
        "recovered": env.intervened & env.win,
    }
    for i in np.unique(env.ids):
        for distant in (False, True):
            match = (env.ids == i) & (far == distant)
            records.append(
                {
                    "task": COMMANDS[i].name,
                    "far": int(distant),
                    "n": int(match.sum()),
                    **{k: int(v[match].sum()) for k, v in events.items()},
                }
            )
    return records


def write(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".pending")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(args: tuple[Path, Recipe, int]) -> str:
    torch.set_num_threads(1)
    path, recipe, seed = args
    path.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    model, start = train(recipe, seed, ROUNDS, UPDATES, WORLDS)
    torch.save(model.state_dict(), path / "actor.pt")
    duration = monotonic() - started
    env = evaluate(model, layout_seed(seed), 128)
    joint = int(env.win.reshape(-1, 128).all(0).sum())
    base = {
        **asdict(recipe),
        "seed": seed,
        "joint": joint,
        "start": start,
        "seconds": round(duration, 3),
    }
    write(path / "dev.csv", [{**base, **r} for r in counts(env)])
    keep = np.ones(len(env.win), bool) if recipe.omit < 0 else env.ids != recipe.omit
    held = env.win[~keep].mean() if not keep.all() else 0
    return f"{path.name} train={duration:.1f}s seen={env.win[keep].mean():.3f} withheld={held:.3f} all={joint}/128"


def jobs(block: str):
    seeds = CONFIRM_SEEDS if block in ("confirm", "optics", "validation") else DEV_SEEDS
    if block in ("integration", "timing"):
        seeds = INTEGRATION_SEEDS
    for i, recipe in enumerate(grid(block)):
        for seed in seeds:
            yield ROOT / block / f"{block}-{i:02}-{seed}", recipe, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="+")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse finished runs from this revision only"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [j for block in args.blocks for j in jobs(block)]
        if args.resume:
            tasks = [
                j
                for j in tasks
                if not ((j[0] / "actor.pt").exists() and (j[0] / "dev.csv").exists())
            ]
        for result in pool.map(run, tasks):
            print(result, flush=True)


if __name__ == "__main__":
    main()
