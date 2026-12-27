"""Paired containment probe with identical hand trajectories.

Each pair differs only in object position, straddling one random tray
edge by the same distance. No task or actor output enters the classifier.
The target here is geometry alone, not legal placement or episode success.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from mini_workbench.transfer.camera import render
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.desk import BIN, Desk, layouts
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, write

from .text import OUT
from .vision import image_evidence

MARGINS = (1, 2, 5, 10)
VIEWS = ((0, 0, 106), (-12, 6, 80), (12, -6, 80))


def paired_scene(seed, margins):
    rng = np.random.default_rng(seed)
    n = len(margins)
    twice = np.repeat(np.arange(n), 2)
    layout = layouts(n, rng).take(twice)
    env = Desk(layout, rng.choice(OMISSIONS, n)[twice], width_grip=True)
    xy = env.goal + rng.uniform(-16, 16, (n, 2))[twice]
    axis = rng.integers(2, size=n)[twice]
    sign = rng.choice([-1, 1], n)[twice]
    gap = np.array(margins)[twice] * np.tile([1, -1], n)
    delta = rng.uniform(-3, 3, (n, 2))[twice]
    delta[env.row, axis] = sign * (BIN[axis] - env.half[env.row, axis] - gap)
    env.obj[env.row, env.item] = env.goal + delta
    np.testing.assert_array_equal(env.inside(), gap > 0)
    return env, xy


def observe(seed, margins, side):
    feats, indistinguishable = [], []
    for i in range(0, len(margins), 128):
        env, xy = paired_scene(seed + i, margins[i : i + 128])
        views, identical = [], []
        for dx, dy, height in VIEWS:
            env.hand[:, :2] = xy + (dx, dy)
            env.hand[:, 2] = height
            if side == 16:
                # The actor decimates a native 32-square raster.
                rgb = render(env, True, False)[0][:, 1::2, 1::2]
            else:
                rgb, _ = render(env, True, False, pixels=side)
            views.append(image_evidence(rgb))
            identical.append((rgb[::2] == rgb[1::2]).all((1, 2, 3)))
        feats.append(np.stack(views, 1))
        indistinguishable.append(np.stack(identical, 1))
    return torch.from_numpy(np.concatenate(feats)), np.concatenate(indistinguishable)


def measure(job):
    seed, side = job
    torch.set_num_threads(1)
    train_depths = np.random.default_rng(seed).uniform(0.5, 12, 3072)
    test_depths = np.tile(MARGINS, 256)
    train, _ = observe(seed * 10000, train_depths, side)
    test, same = observe(73109, test_depths, side)
    results = []
    for views in (1, len(VIEWS)):
        torch.manual_seed(seed)
        x = train[:, :views].flatten(1)
        y = torch.arange(len(x)) % 2 == 0
        model = nn.Sequential(
            nn.Linear(x.size(1), 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        rng = torch.Generator().manual_seed(seed)
        for _ in range(600):
            idx = torch.randint(len(x), (192,), generator=rng)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[idx])[:, 0], y[idx].float()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = model(test[:, :views].flatten(1)).view(-1, 2).sigmoid().numpy()
        for margin in MARGINS:
            rows = test_depths == margin
            inside, outside = scores[rows].T
            results.append(
                {
                    "seed": seed,
                    "side": side,
                    "views": views,
                    "mm": margin,
                    "pairs": int(rows.sum()),
                    "identical_rgb": same[rows, :views].all(1).sum(),
                    "tp": (inside > 0.5).sum(),
                    "fp": (outside > 0.5).sum(),
                    "both": ((inside > 0.5) & (outside <= 0.5)).sum(),
                    "rank": (inside > outside).sum(),
                    "ties": (inside == outside).sum(),
                }
            )
    return results


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, side) for side in (16, 32, 64, 128) for seed in INTEGRATION_SEEDS]
    with ProcessPoolExecutor(5) as pool:
        write(OUT / "rim.csv", [r for group in pool.map(measure, jobs) for r in group])
