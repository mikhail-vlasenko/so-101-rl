"""Replay frozen integration actors with paired changes to drop timing and feedback.

Run python -m research.transfer_review after the integration study. Uses local
checkpoints and cached BGE features. The original rollout and scorer run intact
in each worker, with a longer horizon and instrumentation around Desk.step.
"""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import torch

from mini_workbench.transfer import audit
from mini_workbench.transfer.archive import OUT
from mini_workbench.transfer.checks import load, read
from mini_workbench.transfer.commands import FINAL
from mini_workbench.transfer.desk import CLOSED, Desk
from mini_workbench.transfer.parse import OTHER_ITEMS, fit
from mini_workbench.transfer.runs import jobs, layout_seed, write
from mini_workbench.transfer.sensors import motor

DEADLINE = 40
FRESH = 37609


class DropReplay(Desk):
    def __init__(self, layout, ids, strict_hold=False):
        super().__init__(layout, ids, strict_hold)
        self.dropped = np.zeros(self.n, int)
        self.completed = np.full(self.n, np.inf)
        self.regrasp = np.full(self.n, np.inf)

    def step(self, action, stimulus, magnitude):
        before = self.intervened.copy()
        super().step(action, stimulus, magnitude)
        self.dropped[self.intervened & ~before] = self.tick
        self.completed[self.win] = np.minimum(self.completed[self.win], self.tick)
        regained = before & (self.held == self.item)
        self.regrasp[regained] = np.minimum(self.regrasp[regained], self.tick)

    def counts(self):
        affected = (self.dropped > 0) & (self.dropped <= DEADLINE)
        elapsed = self.completed - self.dropped
        return {
            "n": self.n,
            "affected": affected.sum(),
            "sum_onset": self.dropped[affected].sum(),
            "win40": (self.completed <= DEADLINE).sum(),
            "win64": (self.completed <= 64).sum(),
            "regained40": (self.regrasp[affected] <= DEADLINE).sum(),
            "recovered40": (self.completed[affected] <= DEADLINE).sum(),
            "recovered64": (self.completed[affected] <= 64).sum(),
            "after28": (elapsed[affected] <= 28).sum(),
            "after40": (elapsed[affected] <= DEADLINE).sum(),
        }


def replay(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    actor = load(path, cfg)
    reader = fit(cfg, seed, "bge", len(OTHER_ITEMS))

    class TimedDrop(DropReplay):
        def step(self, action, stimulus, magnitude):
            # Check progress before the current action. Keep the original grip,
            # height, direction and one-intervention conditions in Desk.step.
            if condition == "travel":
                moved = np.abs(self.subject[:, 0] - self.start_xy[:, 0]) >= 12
                stimulus = np.where(moved, stimulus, 0)
            elif condition == "halfway":
                stimulus = np.where(self.halfway, stimulus, 0)
            super().step(action, stimulus, magnitude)

    def feedback(env, previous):
        reading = motor(env, previous)
        if condition == "sensor" and env.tick:
            reading[env.dropped == env.tick, 3] = CLOSED
        return reading

    rows = []
    with (
        patch.object(audit, "Desk", TimedDrop),
        patch.object(audit, "motor", feedback),
        patch.object(audit, "HORIZON", 2 * DEADLINE),
    ):
        for layout in (layout_seed(seed), FRESH):
            for condition in ("original", "sensor", "travel", "halfway"):
                for form in FINAL:
                    env = audit.evaluate(
                        actor, layout, 64, form=form, only=cfg.omit, codes=reader, stress="slip"
                    )
                    rows.append({
                        "run": path.name, "seed": seed, "layout": layout,
                        "form": form, "condition": condition, **env.counts(),
                    })
    return rows


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = [row for batch in pool.map(replay, jobs("integration")) for row in batch]
    expected = {
        (r["run"], int(r["form"])): (int(r["win"]), int(r["affected"]))
        for r in read(OUT / "joint.csv")
        if r["scenario"] == "slip" and r["run"].startswith("integration-")
    }
    observed = {
        (r["run"], r["form"]): (r["win40"], r["affected"])
        for r in rows if r["condition"] == "original" and r["layout"] == layout_seed(r["seed"])
    }
    if len(expected) != 120 or observed != expected or len(rows) != 8 * len(expected):
        raise ValueError("Frozen drop controls disagree with the integration archive")
    write(OUT / "deadlines.csv", rows)


if __name__ == "__main__":
    main()
