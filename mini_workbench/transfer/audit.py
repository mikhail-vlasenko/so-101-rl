"""Closed-loop frozen evaluation. Pair every instruction on identical layouts."""

from __future__ import annotations

import numpy as np
import torch

from .actor import Actor, bank
from .commands import COLOR_TASKS, SIDE_TASKS, TARGET
from .desk import CLOSED, HORIZON, SPEED, Desk, layouts
from .drops import DropClock
from .sensors import PATCHES, Delay, Sensor, locations, motor

CLEAN = "clean"
PHYSICAL = ("shift", "miss", "slip", "tray")
SENSOR = ("blank", "delay", "blind")
STRESS = (*PHYSICAL, *SENSOR)
OPTICS = ("offset", "warm", "decoy")
DELAYS = {
    "delay": (False, True, 1),
    "camera_lag": (True, False, 1),
    "both_lag": (True, True, 1),
    "double_lag": (True, True, 2),
}


@torch.inference_mode()
def evaluate(
    model: Actor,
    seed: int,
    n: int,
    form: int = 0,
    stress: str = CLEAN,
    codes: torch.Tensor | None = None,
    only: int | None = None,
    trace: list | None = None,
    zoom: float = 1.0,
    drops: DropClock | None = None,
) -> Desk:
    if stress not in (
        CLEAN,
        *STRESS,
        *OPTICS,
        *PATCHES,
        *DELAYS,
        "dark",
        "sustain",
        "inertia",
        "vanish",
        "edge",
        "suppressed",
        "objects",
        "destinations",
    ):
        raise ValueError(f"Unknown intervention: {stress}")
    cfg = model.recipe
    pool = COLOR_TASKS if cfg.color else SIDE_TASKS
    if only is not None:
        pool = (only,)
    rng = np.random.default_rng(seed)
    table = layouts(n, rng)
    ids = np.repeat(pool, n)
    env = Desk(
        table.take(np.tile(np.arange(n), len(pool))),
        ids,
        strict_hold=stress == "sustain",
        width_grip=cfg.width_grip,
    )
    if drops is not None and (stress != "slip" or len(drops.dropped) != env.n):
        raise ValueError("A drop clock needs one entry per rollout in a slip evaluation")
    if cfg.view == "pixels" and stress in ("suppressed", "vanish", "objects", "destinations"):
        raise ValueError("Slot interventions require landmark observations")
    if stress in ("edge", "suppressed"):
        # A near-table view with both objects outside the camera. Match the
        # start side across tasks and the two sensor interventions.
        env.hand[:] = [0, -100, 14]
        env.hand[:, 0] = np.tile(rng.permutation(np.arange(n) % 2 * 2 - 1), len(pool)) * 175
    text = (bank(cfg) if codes is None else codes)[ids, form]
    previous = np.zeros((len(ids), 4), "f")
    optics = stress if stress in (*OPTICS, *PATCHES) else CLEAN
    sensor = Sensor(cfg.view, cfg.color, cfg.memory, len(ids), optics, zoom)
    hidden = None
    kind = PHYSICAL.index(stress) + 1 if stress in PHYSICAL else 0
    stimuli = np.tile(rng.choice([-1, 1], n), len(pool)) * kind
    lag = None
    if stress in DELAYS:
        camera, feedback, ticks = DELAYS[stress]
        lag = Delay(np.full(env.n, camera), np.full(env.n, feedback), ticks)
    applied = previous
    for step in range(HORIZON if drops is None else 2 * HORIZON):
        blank = (
            stress == "dark"
            or (stress == "blank" and 5 <= step < 11)
            or (stress == "blind" and step < 6)
        )
        hidden_trays = np.ones(env.n, bool) if stress == "vanish" and step > 0 else None
        obs = sensor.observe(env, rng, np.ones(env.n, bool) if blank else None, hidden_trays)
        if stress == "suppressed":
            obs[:, :2] = 0
        if stress in ("objects", "destinations"):
            # Restore *all* slots in the chosen group, including occluded sites.
            group = slice(0, 2) if stress == "objects" else slice(2, 4)
            obs[:, group, :2] = locations(env, cfg.color)[:, group]
            obs[:, group, 2] = 1
        proprio = motor(env, previous)
        if lag is not None:
            lag.apply(obs, proprio)
        event = stimuli if drops is None else drops.before(env, proprio, stimuli)
        pred, hidden, _ = model(
            torch.from_numpy(obs[:, None]), torch.from_numpy(proprio[:, None]), text, hidden
        )
        previous = np.clip(pred[:, 0].numpy(), -1, 1)
        applied = 0.55 * previous + 0.45 * applied if stress == "inertia" else previous
        if trace is not None:
            trace.append(
                (
                    env.hand.copy(),
                    env.jaw.copy(),
                    env.obj.copy(),
                    env.held.copy(),
                    env.win.copy(),
                    env.intervened.copy(),
                    obs.copy(),
                )
            )
        env.step(applied, event, 44)
        if drops is not None:
            drops.record(env)
    return env


@torch.inference_mode()
def recall(model: Actor, seed: int, n: int, wait: int) -> tuple[int, int, float]:
    """Change tray color order only. Clamp the entire proprioceptive history.

    Start with a wide view. Then replay a common descending approach and
    successful grip, including a variable pause with no tray in view. Score
    the horizontal command at the first carry decision. Physical geometry
    keeps all tray pixels outside the crop after the common approach.
    """
    cfg = model.recipe
    if cfg.view != "wrist" or not cfg.color:
        raise ValueError("Recall needs color instructions with a moving wrist camera")
    rng = np.random.default_rng(seed)
    table = layouts(n, rng)
    ids = rng.choice([i for i in COLOR_TASKS if TARGET[i] >= 2], n)
    layout = table.take(np.repeat(np.arange(n), 2))
    layout.red[:] = np.tile([0, 1], n)
    env = Desk(layout, np.repeat(ids, 2))
    # Use identical safe near grasps with either object in front.
    env.obj[env.row, env.item] = [0, -80]
    env.obj[env.row, 1 - env.item] = [0, 30]
    env.hand[:] = [0, 0, 144]
    text = bank(cfg)[env.ids, 0]
    sensor = Sensor(cfg.view, True, cfg.memory, env.n)
    hidden = None
    prev = np.zeros((env.n, 4), "f")
    # The final z of 82 mm has a footprint ending below y=86 mm.
    path = [
        (0, 144, 1.0),
        (-29, 122, 1.0),
        (-55, 100, 1.0),
        (-80, 78, 1.0),
        (-80, 56, 1.0),
        (-80, 34, 1.0),
        (-80, 12, 1.0),
    ]
    path += [(-80, 4, 1.0)] * (wait + 1)
    path += [
        (-80, 4, 0.59),
        (-80, 4, CLOSED),
        (-80, 26, CLOSED),
        (-80, 48, CLOSED),
        (-80, 70, CLOSED),
        (-80, 82, CLOSED),
    ]
    for y, z, jaw in path:
        old = env.hand.copy()
        old_jaw = env.jaw.copy()
        env.hand[:] = [0, y, z]
        env.jaw[:] = jaw
        prev[:, :3] = (env.hand - old) / SPEED
        prev[:, 3] = np.where(old_jaw < 1.0, -1.0, np.where(jaw < 1.0, -1.0, 1.0))
        obs = sensor.observe(env, rng)
        proprio = motor(env, prev)
        pred, hidden, _ = model(
            torch.from_numpy(obs[:, None]), torch.from_numpy(proprio[:, None]), text, hidden
        )
    dx = np.clip(pred[:, 0, 0].numpy(), -1, 1)
    signed = dx * (2 * env.side - 1)
    correct = signed > 0.1
    return int(correct.sum()), int(correct.reshape(n, 2).all(1).sum()), float(signed.mean())
