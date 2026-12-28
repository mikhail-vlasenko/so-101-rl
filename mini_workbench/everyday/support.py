"""Optional abstention on unfamiliar language, independent of motor control.

Estimate how unusual a goal is under a regularized second moment of the
training vectors. Never replace a vector or infer a discrete request.
Set the cutoff on supported calibration prompts without outcome labels.
Triggered abstentions always count as timeouts in the automated benchmark.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from mini_workbench.completion import audit
from mini_workbench.transfer.runs import write

from . import capacity, decision, score
from . import completion as done
from .task import TASKS
from .text import PLAIN, TRAIN


class Support(NamedTuple):
    inverse: torch.Tensor
    limit: float

    def accepts(self, z):
        return ((z @ self.inverse) * z).sum(-1) <= self.limit


def calibrate(job, codes):
    supported = codes[list(job.training)]
    data = supported[:, :TRAIN].flatten(0, 1)
    gram = data.T @ data / len(data)
    inverse = torch.linalg.inv(gram + 0.001 * torch.eye(gram.shape[0]))
    dev = supported[:, TRAIN + PLAIN : TRAIN + PLAIN + 2].flatten(0, 1)
    limit = torch.quantile(((dev @ inverse) * dev).sum(-1), 0.95)
    return Support(inverse, float(limit))


def score_batch(job, test, head, guard, split):
    out = []
    p = decision.signals(test, head)
    accepted = guard.accepts(test.text).numpy()
    for name, probs in p.items():
        ticks = audit.crossings(probs, audit.FIXED)
        for abstain in (False, True):
            called = np.where(accepted, ticks, -1) if abstain else ticks
            counts = audit.decisions(called, test.truth)
            for task in np.unique(test.ids):
                ix = test.ids == task
                out.append(
                    dict(
                        seed=job.seed,
                        omit=job.omit,
                        split=split,
                        head=name,
                        filter=int(abstain),
                        **score.info(job, task),
                        n=int(ix.sum()),
                        withheld_signal=int((ix & ~accepted & (ticks >= 0)).sum())
                        if abstain
                        else 0,
                        rejected=int((ix & ~accepted).sum()) if abstain else 0,
                        **audit.counts(counts, ix),
                    )
                )
    return out


def run(job):
    policy, codes, speakers, ids = done.frozen(job)
    guard = calibrate(job, codes)
    head = decision.Detector.load(job, "veto", "fixed", 1).models
    # Use the exact goal passed to the actor on each trial.
    test = done.collect(job, policy, codes, decision.FINAL, TASKS, TRAIN, PLAIN)
    rows = score_batch(job, test, head, guard, "ordinary")
    del test
    speaker = decision.speaker_test(job, policy, speakers, ids)
    rows.extend(score_batch(job, speaker, head, guard, "speaker"))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        write(
            done.OUT / "support.csv",
            [r for group in pool.map(run, capacity.folds()) for r in group],
        )
