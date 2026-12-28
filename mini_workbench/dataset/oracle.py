"""Diagnostic only. Replace each request with the correct historical literal.

Replay the original skip actor on the exact held-out speaker starts.
This gives a reference for perfect interpretation. No trained reader
receives a true class, and no actual language model performed a rewrite.
"""

import numpy as np
import torch

from mini_workbench.followup import bank
from mini_workbench.transfer.runs import layout_seed, write
from research.transfer_review import FRESH

from . import models, motor, score
from .data import NAMES, OUT
from .offline import FOLDS, Job


def replay(job):
    rows = [r for r in models.corpus() if r.split == "test" and r.task < 10]
    policy = motor.load(job)
    literal = bank.features()[[r.task for r in rows], 0]
    result = []
    for layout in (layout_seed(job.seed), FRESH):
        b, ids = score.speaker_rollout(job, policy, layout, literal, rows)
        for task in (0, 1, job.omit):
            ix = np.flatnonzero((ids >= 0) & (b.env.requests == task))
            for subset, sel in (
                ("speakers", ix),
                ("noun_alias", [i for i in ix if rows[ids[i]].noun_alias]),
                ("indirect", [i for i in ix if task < 2 and "i" in rows[ids[i]].flags]),
            ):
                if len(sel):
                    result.append(
                        dict(
                            seed=job.seed,
                            omit=job.omit,
                            layout=layout,
                            subset=subset,
                            task=NAMES[task],
                            **score.measure(b, sel),
                        )
                    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    write(OUT / "oracle.csv", [r for s, o in FOLDS for r in replay(Job("legacy", s, o))])
