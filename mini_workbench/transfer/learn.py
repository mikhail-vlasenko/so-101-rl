"""Batched corrective imitation. Re-query the teacher on the learner's states.

An update round draws from one fixed, perturbed demonstration set and the
latest closed-loop batch. Teacher information is confined to the labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .actor import Actor, Recipe, bank
from .audit import evaluate
from .camera import SCALE
from .commands import COLOR_TASKS, ITEM, PLACE, SIDE_TASKS, TARGET, TRAIN_FORMS, VERB
from .desk import HORIZON, Desk, layouts
from .sensors import Delay, Sensor, motor
from .teacher import correction

BATCH = 48


@dataclass
class Examples:
    obs: Tensor
    proprio: Tensor
    text: Tensor
    live: Tensor
    actions: Tensor
    ids: Tensor
    geometry: Tensor | None
    masks: Tensor | None


def train_ids(recipe: Recipe) -> np.ndarray:
    pool = COLOR_TASKS if recipe.color else SIDE_TASKS
    return np.array([i for i in pool if i != recipe.omit])


@torch.no_grad()
def collect(
    model: Actor, codes: Tensor, seed: int, n: int, beta: float, rehearse: bool
) -> Examples:
    cfg = model.recipe
    model.eval()
    rng = np.random.default_rng(seed)
    ids = rng.choice(train_ids(cfg), n)
    env = Desk(layouts(n, rng), ids, width_grip=cfg.width_grip)
    # Vary the number and direction of approach ticks to break clock shortcuts.
    env.hand[:] = rng.uniform([-110, -120, 60], [110, 96, 145], size=env.hand.shape)
    env.jaw[:] = rng.uniform(0.55, 1, n)
    text = codes[ids, rng.integers(TRAIN_FORMS, size=n)]
    stimulus = np.zeros(n, int)
    if rehearse:
        stimulus = rng.choice([0, 0, 0, 0, 1, 2, 3, 4], n) * rng.choice([-1, 1], n)
        if cfg.width_grip:
            # Keep the layout, learner noise and event choice paired with the
            # fixed-grip control. One third of scheduled slips are early.
            phase = np.random.default_rng([seed, 223])
            env.drop_progress[:] = np.where(phase.random(n) < 1 / 3, 0, phase.uniform(0.1, 0.6, n))
    disappear = None
    if cfg.overview != "none":
        rows = rng.random(n) < 0.5
        env.hand[rows] = [0, 0, 144]
        if cfg.overview == "hide":
            disappear = rows
    zoom = rng.uniform(0.75, 1.25, n).astype("f") if cfg.lens else 1.0
    sensor = Sensor(cfg.view, cfg.color, cfg.memory, n, zoom=zoom)
    lag = None
    if cfg.timing:
        timing_rng = np.random.default_rng([seed, 137])
        camera_lag, motor_lag = timing_rng.random((2, n)) < 0.5
        lag = Delay(camera_lag, motor_lag)
    hidden = None
    previous = np.zeros((n, 4), "f")
    observations, motors, actions, live = [], [], [], []
    geometry, masks = [], []
    for step in range(HORIZON):
        obs = sensor.observe(env, rng, hide_trays=disappear if step else None)
        proprio = motor(env, previous)
        if lag is not None:
            lag.apply(obs, proprio)
        if cfg.auxiliary:
            geometry.append(
                np.column_stack(
                    (
                        (env.subject - env.hand[:, :2]) / SCALE,
                        (env.goal - env.hand[:, :2]) / SCALE * env.place[:, None],
                        env.held == env.item,
                    )
                ).astype("f")
            )
        if cfg.segment:
            masks.append(sensor.labels)
        label = correction(env, cfg.footprint)
        observations.append(obs)
        motors.append(proprio)
        actions.append(label)
        live.append(~env.done)
        act = label
        if beta < 1:
            pred, hidden, _ = model(
                torch.from_numpy(obs[:, None]), torch.from_numpy(proprio[:, None]), text, hidden
            )
            act = np.where(rng.random((n, 1)) < beta, label, pred[:, 0].numpy())
        noise = rng.normal(0, 0.055 if beta < 1 else 0.12, act.shape)
        previous = np.clip(act + noise, -1, 1).astype("f")
        env.step(previous, stimulus, 27)
    return Examples(
        torch.from_numpy(np.stack(observations, 1)),
        torch.from_numpy(np.stack(motors, 1)),
        text,
        torch.from_numpy(np.stack(live, 1)),
        torch.from_numpy(np.stack(actions, 1)),
        torch.from_numpy(ids),
        torch.from_numpy(np.stack(geometry, 1)) if geometry else None,
        torch.from_numpy(np.stack(masks, 1)) if masks else None,
    )


def train(recipe: Recipe, seed: int, rounds: int, updates: int, worlds: int) -> tuple[Actor, int]:
    torch.manual_seed(seed)
    codes = bank(recipe)
    model = Actor(recipe, codes.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    if recipe.mastery and (not recipe.disturb or recipe.omit >= 0):
        raise ValueError("Mastery requires all placements and a disturbance curriculum")
    start = 0 if recipe.disturb and not recipe.mastery else -1
    demo = collect(model, codes, seed * 1000, worlds * 2, 1.0, start == 0)
    for r in range(rounds):
        opt.param_groups[0]["lr"] = 0.003 * min(1.0, 2 * (1.0 - r / rounds))
        if recipe.mastery and start < 0 and r:
            test = evaluate(model.eval(), 700000 + seed, 32)
            if test.win[test.place].mean() >= 0.8:
                start = r
        data = (
            demo
            if r == 0
            else collect(
                model, codes, seed * 1000 + r, worlds, max(0.0, 0.45 - r * 0.08), start >= 0
            )
        )
        model.train()
        for u in range(updates):
            examples = demo if u % 4 == 0 else data
            idx = torch.randint(len(examples.live), (BATCH,))
            pred, _, (geometry, logits) = model(
                examples.obs[idx], examples.proprio[idx], examples.text[idx], None
            )
            loss = (pred - examples.actions[idx]).square().mean(-1)
            if recipe.auxiliary:
                loss = loss + 0.25 * (geometry - examples.geometry[idx]).square().mean(-1)
            if recipe.segment:
                loss = loss + 0.5 * model.cnn.segmentation(logits, examples.masks[idx])
            valid = examples.live[idx]
            error = (loss * valid).sum() / valid.sum()
            if recipe.fusion == "roles" and recipe.language != "bits":
                ids = examples.ids[idx].numpy()
                v, i, d = model.roles(examples.text[idx])
                place = torch.from_numpy(VERB[ids] == PLACE)
                error = error + 0.1 * (
                    F.nll_loss(v.clamp_min(1e-8).log(), torch.from_numpy(VERB[ids]))
                    + F.nll_loss(i.clamp_min(1e-8).log(), torch.from_numpy(ITEM[ids]))
                    + F.nll_loss(
                        d.clamp_min(1e-8).log(), torch.from_numpy(TARGET[ids] % 2), reduction="none"
                    )
                    .mul(place)
                    .mean()
                )
            opt.zero_grad(set_to_none=True)
            error.backward()
            clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return model.eval(), start
