"""Carry the two development winners and a compositional control into the desk.

Identical Queries + skip initialization, imitation loss, scene and action
sampling, 16 rounds of 100 updates. Replace only the language encoder by
an identity over frozen precomputed directions. No decoder or task ID
crosses the policy boundary. Readout weights are never trained on actions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import monotonic

import numpy as np
import torch
from torch import nn

from mini_workbench.followup import bank, train
from mini_workbench.followup.policy import BASE_CAPACITY, GRID, Policy
from mini_workbench.transfer.runs import write

from . import models
from .data import CACHE, OUT
from .offline import FOLDS, Job, restore, winners

# The partial-label treatment is a specific test of the unseen combination.
# Run that control even if it falls outside the development top two.
CONTROL = "position_matched"
# Zero motor updates. These two objectives already target the old coordinate system.
SWAPS = {"swap_distill": "distill", "swap_joint": "position_joint"}


def candidates():
    return list(dict.fromkeys([*winners(), CONTROL]))


def path(job):
    return CACHE / f"motor-{job.name}-{job.seed}-{job.omit}.pt"


def actor(seed, size, capacity=BASE_CAPACITY):
    policy = Policy(replace(GRID["skip"], size=size), seed, capacity)
    policy.encoder = nn.Identity()
    return policy


def samples(rows, omit, seed):
    choices = [
        [i for i, r in enumerate(rows) if r.split == "train" and r.task == task and r.task != omit]
        for task in bank.MOTOR_TASKS
    ]
    # A large repeated pool makes sampling approximately uniform across
    # the slightly different per-task counts. No excluded command is encoded.
    size = 8 * max(map(len, choices))
    rng = np.random.default_rng(seed)
    result = np.full((len(choices), size), -1, dtype=int)
    for task, ids in enumerate(choices):
        if task != omit:
            result[task] = np.resize(rng.permutation(ids), size)
    return result


def fit(job):
    torch.set_num_threads(1)
    start = monotonic()
    reader, _ = restore(job)
    ids = samples(models.corpus(), job.omit, job.seed)
    keep = ids >= 0
    selected, inverse = np.unique(ids[keep], return_inverse=True)
    codes = torch.full((*ids.shape, models.DIM), torch.nan)
    codes[keep] = models.infer(reader, selected)[0][inverse]
    policy = actor(job.seed, ids.shape[1])
    train.optimize(policy, codes, job.seed, job.omit)
    seconds = round(monotonic() - start, 3)
    torch.save(policy.state_dict(), path(job))
    return dict(**job._asdict(), prompts=len(selected), pool=ids.shape[1], seconds=seconds)


def load(job):
    if job.name == "legacy" or job.name in SWAPS:
        policy, _ = train.load(train.Job("skip", job.seed, job.omit))
        if job.name in SWAPS:
            policy.encoder = nn.Identity()
        return policy
    policy = actor(job.seed, bank.SIZES[-1])
    policy.load_state_dict(torch.load(path(job), weights_only=True))
    return policy.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    names = candidates()
    jobs = [Job(k, s, o) for s, o in FOLDS for k in names]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(fit, jobs):
            print(row, flush=True)
            rows.append(row)
        write(OUT / "motor_runs.csv", rows)
