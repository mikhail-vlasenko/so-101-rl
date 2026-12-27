"""Locate failures after contact in the matched 1x and 3x practice runs.

Replay the ordinary bank. Only count events through the first physical
success, irreversible failure or deadline. Check that these extra counters
leave the primary win and failure counts unchanged.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.followup.evaluate import Case
from mini_workbench.transfer.desk import HORIZON
from mini_workbench.transfer.runs import write

from .fit import jobs, load
from .score import FIELDS, LAYOUTS, info, key, started, stats
from .summary import read
from .task import OUT, TASKS, Everyday
from .text import PLAIN, TOTAL, TRAIN


class Tracked(Everyday):
    def __init__(self, layout, requests):
        super().__init__(layout, requests)
        self.raised = self.failed.copy()
        self.lowered = self.failed.copy()
        self.valid_release = self.failed.copy()

    def step(self, action, stimulus, magnitude):
        active = ~self.win & ~self.failed & (self.tick < HORIZON)
        super().step(action, stimulus, magnitude)
        loaded = self.held == self.item
        self.raised |= active & self.grip & loaded & self.failed
        # A loaded sample at or below the reference teacher's opening height.
        self.lowered |= (
            active & self.place & loaded & self.elevated & self.inside() & (self.hand[:, 2] <= 40)
        )
        self.valid_release |= active & self.placed


@torch.inference_mode()
def replay(job):
    torch.set_num_threads(1)
    policy, reader, x, _ = load(job)
    z = reader(x)[: len(TASKS) * TOTAL].reshape(len(TASKS), TOTAL, -1)
    results = []
    for layout in LAYOUTS:
        b = started(layout, [Case(i) for i in TASKS], job.omit, TRAIN, PLAIN, trial=Tracked)
        b.run(policy, z)
        for i in TASKS:
            ix = b.group(i)
            results.append(
                dict(
                    **key(job),
                    layout=layout,
                    **info(job, i),
                    **stats(b, ix),
                    raised=b.env.raised[ix].sum(),
                    over=b.events["over"][ix].sum(),
                    lowered=b.env.lowered[ix].sum(),
                    valid_release=b.env.valid_release[ix].sum(),
                )
            )
    return results


def verify(rows):
    def index(r):
        return r["name"], int(r["seed"]), int(r["omit"]), int(r["layout"]), r["task"]

    clean = {
        index(r): r
        for r in read("commands")
        if r["split"] == "ordinary" and r["name"] in ("wide-small-free", "extended-small-free")
    }
    for row in rows:
        orig = clean.pop(index(row))
        if any(int(orig[f]) != row[f] for f in (*FIELDS, "end")):
            raise ValueError(f"Replay mismatch for {index(row)}")
    if clean:
        raise ValueError("Missing practice replays")


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        trials = [j for j in jobs() if j.name in ("wide-small-free", "extended-small-free")]
        rows = [r for group in pool.map(replay, trials) for r in group]
    verify(rows)
    write(OUT / "progress.csv", rows)
