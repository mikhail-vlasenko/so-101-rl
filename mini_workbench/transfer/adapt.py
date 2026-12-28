"""Sparse post-imitation adaptation to dropped objects.

Fit the *whole* recurrent actor with a clipped likelihood ratio and fixed
diagonal exploration. Compute Monte Carlo advantages with a batch baseline at
each time step. This test gives no reward for lift, reaching or progress.
The slip trigger changes physics only and is hidden from the optimizer.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from mini_workbench.curiosity import RNDBatchNorm
from mini_workbench.flat_transfer import _ar1_log_prob

from .actor import Actor, Recipe, bank
from .audit import evaluate
from .checks import load
from .commands import OMISSIONS, ROOT
from .desk import HORIZON, Desk, layouts
from .runs import CONFIRM_SEEDS, jobs, layout_seed, write
from .sensors import MOTOR, SLOTS, Sensor, motor

NOISE = torch.tensor([0.11, 0.11, 0.12, 0.17])
BATCH = 96
UPDATES = 80


@torch.no_grad()
def sample(model: Actor, seed: int, codes: Tensor, generator: torch.Generator, rho: float):
    rng = np.random.default_rng(seed)
    ids = rng.choice(OMISSIONS, BATCH)
    env = Desk(layouts(BATCH, rng), ids, width_grip=model.recipe.width_grip)
    stimuli = rng.choice([-3, 3], BATCH)
    sensor = Sensor(model.recipe.view, False, model.recipe.memory, BATCH)
    prev = np.zeros((BATCH, 4), "f")
    hidden = None
    text = codes[ids, 0]
    data = []
    residual = None
    for _ in range(HORIZON):
        obs = torch.from_numpy(sensor.observe(env, rng))
        state = torch.from_numpy(motor(env, prev))
        mean, hidden, _ = model(obs[:, None], state[:, None], text, hidden)
        noise = NOISE * torch.randn(BATCH, 4, generator=generator)
        if rho and residual is not None:
            noise = rho * residual + np.sqrt(1 - rho**2) * noise
        raw = mean[:, 0] + noise
        residual = raw - mean[:, 0]
        prev = raw.clamp(-1, 1).numpy()
        live = torch.from_numpy(~env.done)
        env.step(prev, stimuli, 27)
        win = live & torch.from_numpy(env.win)
        data.append((obs, state, mean[:, 0], raw, live, win))
    return text, [torch.stack(t, dim=1) for t in zip(*data, strict=True)], env


def advantages(rewards: Tensor, live: Tensor) -> Tensor:
    returns = rewards.flip(1).cumsum(1).flip(1)
    mean = (returns * live).sum(0) / live.sum(0).clamp_min(1)
    adv = (returns - mean) * live
    return adv / adv[live].std().clamp_min(1e-5)


def probe(
    model: Actor,
    step: int,
    seed: int,
    gated: bool,
    moves: int,
    wins: int,
    discoveries: int,
    triggered: int,
) -> dict:
    result = {
        "seed": seed,
        "gated": gated,
        "update": step,
        "active": moves,
        "train_wins": wins,
        "first_win": discoveries,
        "triggered": triggered,
    }
    for scenario in ("clean", "slip"):
        e = evaluate(model, layout_seed(seed), 64, stress=scenario)
        result[scenario] = int(e.win[e.place].sum())
        result["n"] = int(e.place.sum())
        if scenario == "slip":
            result["affected"] = int(e.intervened.sum())
    return result


def log_probability(pred: Tensor, raw: Tensor, rho: float) -> Tensor:
    # Recompute the previous residual under each candidate actor.
    prev = torch.roll(raw - pred, 1, dims=1)
    history = torch.arange(raw.shape[1]) > 0
    return _ar1_log_prob(pred, NOISE, raw, prev, history, rho)[0]


def run(job: tuple[Path, int, bool, float]) -> list[dict]:
    torch.set_num_threads(1)
    parent, seed, gated, rho = job
    block = "confirm" if seed in CONFIRM_SEEDS else "ladder"
    cfg = next(cfg for path, cfg, _ in jobs(block) if path == parent)
    torch.manual_seed(seed)
    model = load(parent, cfg)
    codes = bank(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=0.00006)
    rnd = RNDBatchNorm(SLOTS * 3 + MOTOR, coef=0.04, update_epochs=1, seed=seed) if gated else None
    noise = torch.Generator().manual_seed(13000 + seed)
    moves = wins = first = triggered = 0
    records = [probe(model, 0, seed, gated, moves, wins, first, triggered)]
    recent = deque(maxlen=5)
    for step in range(1, UPDATES + 1):
        text, (obs, state, old, raw, live, win), env = sample(
            model, 100000 + seed * 100 + step, codes, noise, rho
        )
        reward = win.float()
        if rnd is not None:
            gate = max(0.0, 1.0 - 2.0 * float(np.mean(recent))) if recent else 1.0
            inputs = torch.cat((obs.flatten(2), state), -1)
            bonus, _ = rnd.score_and_update(inputs[live].numpy())
            reward[live] += torch.from_numpy(bonus) * gate
        recent.append(env.win.mean())
        moves += int(live.sum())
        wins += int(env.win.sum())
        triggered += int(env.intervened.sum())
        if wins and not first:
            first = step
        adv = advantages(reward, live)
        if adv.any():
            for _ in range(3):
                pred, _, _ = model(obs, state, text, None)
                if rho:
                    diff = log_probability(pred, raw, rho) - log_probability(old, raw, rho)
                else:
                    diff = (
                        ((raw - old).square() - (raw - pred).square()) / (2 * NOISE.square())
                    ).sum(-1)
                ratio = diff.clamp(-12, 12).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)[live].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        if step % 20 == 0:
            records.append(probe(model, step, seed, gated, moves, wins, first, triggered))
    return [{**r, "rho": rho} for r in records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    tasks = [
        (p, seed, gated, rho)
        for p, cfg, seed in jobs("confirm" if args.confirm else "ladder")
        if cfg == Recipe(view="wrist")
        for gated in (False, True)
        for rho in ((0.0, 0.7) if args.confirm else (0.0,))
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for rows in pool.map(run, tasks) for r in rows]
    write(ROOT / ("adapt_confirm.csv" if args.confirm else "adapt.csv"), records)
