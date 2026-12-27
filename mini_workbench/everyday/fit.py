"""Cross desk breadth, backbone and geometry at fixed updates.

One additional BGE-small control triples motor practice for the wider suite.

The two language learners use the same centered, normalized linear 24-D
projection and identical training examples. The free reader learns a
classification head and pairwise overlap like the earlier study. Anchored
adds a cosine target with separate, consistent variation for the action,
item and side. No classifier, labels or prototype lookup feeds the policy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.dataset.embed import BACKBONES
from mini_workbench.dataset.motor import actor
from mini_workbench.followup import train
from mini_workbench.followup.probe import DIM
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, ROUNDS, write

from .task import (
    ACTIONS,
    CACHE,
    CORE,
    INTENTS,
    ITEM,
    OUT,
    SIDE,
    TASKS,
    Everyday,
    guide,
    supported,
    withheld,
)
from .text import TOTAL, TRAIN, source

VERBS = torch.tensor([ACTIONS.index(a) for a, _, _ in INTENTS])
ITEMS = torch.tensor(ITEM)
SIDES = torch.tensor(SIDE + 1)
LABELS = torch.stack((VERBS, ITEMS, SIDES), 1)


class Job(NamedTuple):
    seed: int
    omit: int
    scope: str
    backbone: str
    anchored: bool

    @property
    def name(self):
        if self.backbone == "legacy":
            return "legacy"
        return "-".join((self.scope, self.backbone, "anchor" if self.anchored else "free"))

    @property
    def path(self):
        return CACHE / f"{self.name}-{self.seed}-{self.omit}.pt"

    @property
    def tasks(self):
        return CORE if self.scope == "core" else TASKS

    @property
    def training(self):
        return supported(self.scope != "core", self.omit, self.scope == "rotate")

    @property
    def missing(self):
        return withheld(self.omit, self.scope == "rotate")

    @property
    def omissions(self):
        missing = self.missing
        return [i for i in self.tasks if missing[i]]

    @property
    def rounds(self):
        return ROUNDS * (3 if self.scope == "extended" else 1)


def jobs():
    variants = list(product(("core", "wide"), ("small", "base"), (False, True)))
    variants.extend(
        [("rotate", "small", False), ("rotate", "base", False), ("extended", "small", False)]
    )
    return [
        Job(s, o, scope, backbone, anchored)
        for s, o in product(INTEGRATION_SEEDS, OMISSIONS)
        for scope, backbone, anchored in variants
    ]


def anchors(seed):
    # An arbitrary orthogonal basis, shared across readers within a seed.
    rng = torch.Generator().manual_seed(31415 + seed)
    basis = torch.linalg.qr(torch.randn(DIM, DIM, generator=rng))[0]
    noun = (ITEMS.float() * 2 - 1)[:, None] * basis[-2]
    side = torch.tensor(np.choose(SIDE + 1, (0, -1, 1)), dtype=torch.float)[:, None] * basis[-1]
    return F.normalize(basis[VERBS] + noun + side)


@cache
def expected_texts():
    table, extra = source()
    return np.array([*table.flat, *(r.text for r in extra)]), [r.task for r in extra]


def features(name):
    texts, ids = expected_texts()
    with np.load(CACHE / f"{name}.npz") as f:
        if (
            f["revision"] != BACKBONES[name][1]
            or not np.array_equal(f["texts"], texts)
            or not np.array_equal(f["extra"], ids)
        ):
            raise ValueError("Rebuild everyday embeddings")
        return torch.from_numpy(f["vectors"]), f["extra"]


class Reader(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.project = nn.Linear(width, DIM)
        self.head = nn.Linear(DIM, len(ACTIONS) + 2 + 3)

    def forward(self, x):
        return F.normalize(self.project((x - self.mean) * 32))

    def scores(self, z):
        verb, item, side = self.head(z * 5).split((len(ACTIONS), 2, 3), dim=1)
        return verb[:, VERBS] + item[:, ITEMS] + side[:, SIDES]


def training_inputs(job, x):
    table = x[: len(TASKS) * TOTAL].reshape(len(TASKS), TOTAL, -1)
    return table[list(job.training), :TRAIN]


@torch.no_grad()
def training_codes(job, reader, x):
    codes = torch.full((len(TASKS), TRAIN, DIM), torch.nan)
    codes[list(job.training)] = reader(training_inputs(job, x))
    return codes


def language(job, x):
    torch.manual_seed(job.seed)
    ids = torch.tensor(job.training)
    values = training_inputs(job, x)
    net = Reader(x.shape[-1])
    net.mean.copy_(values.mean((0, 1)))
    targets = anchors(job.seed)[ids]
    labels = LABELS[ids]
    overlap = (labels[:, None] == labels).float().mean(-1) * 2 - 1
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    rng = torch.Generator().manual_seed(job.seed)
    for _ in range(320):
        i = torch.randint(len(ids), (128,), generator=rng)
        j = torch.randint(TRAIN, (128,), generator=rng)
        z = net(values[i, j])
        # The denominator is all syntactically possible combinations for
        # this scope, with no positive training text from the omitted set.
        logits = net.scores(z)[:, : len(job.tasks)]
        loss = (
            F.cross_entropy(logits, ids[i]) + 2 * (z @ z.T - overlap[i[:, None], i]).square().mean()
        )
        if job.anchored:
            loss = loss + 6 * (1 - (z * targets[i]).sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def fit(job):
    torch.set_num_threads(1)
    start = monotonic()
    x, _ = features(job.backbone)
    net = language(job, x)
    tasks = job.training
    codes = training_codes(job, net, x)
    language_seconds = monotonic() - start
    policy = actor(job.seed, TRAIN)
    suite = train.Suite(tasks, Everyday, guide, job.rounds)
    train.optimize(policy, codes, job.seed, job.omit, suite)
    torch.save({"reader": net.state_dict(), "actor": policy.state_dict()}, job.path)
    return {
        "name": job.name,
        "seed": job.seed,
        "omit": job.omit,
        "tasks": len(tasks),
        "forms": TRAIN,
        "language_seconds": round(language_seconds, 3),
        "motor_seconds": round(monotonic() - start - language_seconds, 3),
    }


def read_checkpoint(job):
    saved = torch.load(job.path, weights_only=True)
    x, extra = features(job.backbone)
    net = Reader(x.shape[1])
    net.load_state_dict(saved["reader"])
    return saved["actor"], net.eval(), x, extra


def load(job):
    weights, net, x, extra = read_checkpoint(job)
    policy = actor(job.seed, TRAIN)
    policy.load_state_dict(weights)
    return policy.eval(), net, x, extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(fit, jobs()):
            results.append(result)
            print(result, flush=True)
    write(OUT / "runs.csv", results)
