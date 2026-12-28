"""Can a small continuous adapter reuse an existing motor policy?

Fit a single affine ridge map from the learned 24-D vector to the historical
actor's canonical 24-D vector on supported training commands. Neither prompt
classification nor canonical lookup is required at inference. Evaluate as a
separate exploratory transfer experiment after development selection.
"""

from concurrent.futures import ProcessPoolExecutor

import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.followup import bank, train
from mini_workbench.transfer.runs import write

from . import bias, models, score
from .data import CANON, OUT
from .offline import FOLDS, Job, restore


def ridge(x, y):
    # Center to leave the intercept unpenalized. One unit of diagonal
    # regularization in the summed loss for unit-normalized directions.
    xbar = x.double().mean(0)
    ybar = y.double().mean(0)
    a = x.double() - xbar
    b = y.double() - ybar
    w = torch.linalg.solve(a.T @ a + torch.eye(a.size(1), dtype=a.dtype), a.T @ b)
    return w.float(), (ybar - xbar @ w).float()


def align(job):
    torch.set_num_threads(1)
    if job.name in bias.EXTRA:
        reader, _ = models.fit(bias.EXTRA[job.name], job.seed, job.omit)
    else:
        reader, _ = restore(job)
    return evaluate(job, reader)


@torch.inference_mode()
def evaluate(job, reader):
    policy, _ = train.load(train.Job("skip", job.seed, job.omit))
    rows = models.corpus()
    indices = [
        i for i, r in enumerate(rows) if r.split == "train" and r.task < 10 and r.task != job.omit
    ]
    canonical = bank.features()[:, 0]
    y = policy.encoder(canonical[[rows[i].task for i in indices]])
    z = models.infer(reader, indices)[0]
    w, b = ridge(z, y)
    policy.encoder = nn.Identity()
    ids = [i for i, r in enumerate(rows) if r.split == "test" and r.task < 10]
    test = [rows[i] for i in ids]
    original, x, logits = score.dense_inputs(reader, len(rows) + len(CANON), ids)
    posterior = logits.softmax(-1).numpy()
    result = score.assess(
        job,
        policy,
        F.normalize(original @ w + b, dim=-1),
        F.normalize(x @ w + b, dim=-1),
        test,
        posterior,
    )
    return result["motor"]


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            Job(name, s, o)
            for s, o in FOLDS
            for name in ("position_joint", "position_matched", "base", "base_matched")
        ]
        write(OUT / "alignment.csv", [r for rows in pool.map(align, jobs) for r in rows])
