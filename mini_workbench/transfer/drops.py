"""Pair a fixed episode deadline with time since the first forced drop.

Only exposures by the normal deadline enter conditional recovery rates.
Record events at the end of the step. Gate the next intervention on progress
already observed, without exposing the clock or intervention to the actor.
"""

import numpy as np

from .desk import CLOSED, HORIZON, Desk


class DropClock:
    def __init__(self, n: int, condition: str):
        if condition not in ("original", "sensor", "travel", "halfway"):
            raise ValueError(condition)
        self.condition = condition
        self.dropped = np.zeros(n, int)
        self.completed = np.full(n, np.inf)
        self.regrasp = np.full(n, np.inf)

    def before(self, env: Desk, motor: np.ndarray, stimulus: np.ndarray) -> np.ndarray:
        if self.condition == "travel":
            moved = np.abs(env.subject[:, 0] - env.start_xy[:, 0]) >= 12
            return np.where(moved, stimulus, 0)
        if self.condition == "halfway":
            return np.where(env.halfway, stimulus, 0)
        if self.condition == "sensor" and env.tick:
            # Mask only the first post-slip aperture sample on the fixed-grip desk.
            if env.width_grip:
                raise ValueError("Variable-width drops already preserve jaw aperture")
            motor[self.dropped == env.tick, 3] = CLOSED
        return stimulus

    def record(self, env: Desk):
        self.dropped[env.intervened & (self.dropped == 0)] = env.tick
        self.completed[env.win & np.isinf(self.completed)] = env.tick
        regained = (self.dropped > 0) & (env.held == env.item)
        self.regrasp[regained & np.isinf(self.regrasp)] = env.tick

    def counts(self) -> dict:
        affected = (self.dropped > 0) & (self.dropped <= HORIZON)
        elapsed = self.completed - self.dropped
        return {
            "n": len(affected),
            "affected": affected.sum(),
            "sum_onset": self.dropped[affected].sum(),
            "win40": (self.completed <= HORIZON).sum(),
            "win64": (self.completed <= 64).sum(),
            "regained40": (self.regrasp[affected] <= HORIZON).sum(),
            "recovered40": (self.completed[affected] <= HORIZON).sum(),
            "recovered64": (self.completed[affected] <= 64).sum(),
            "after28": (elapsed[affected] <= 28).sum(),
            "after40": (elapsed[affected] <= HORIZON).sum(),
        }
