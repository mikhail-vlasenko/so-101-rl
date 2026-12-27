"""Rank fixed-budget readers on independent development writers, then evaluate.

Select with equal weight on supported placement accuracy and all supported
motor requests. Neither the omitted command nor test writers participate in
ranking or temperature scaling. Each fit gets the same 320 update budget.
Retrieval compares to all canonical strings, including the withheld query.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from mini_workbench.followup import bank, probe
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, write

from . import models
from .data import CACHE, CANON, OUT

FOLDS = tuple(product(INTEGRATION_SEEDS, OMISSIONS))


class Job(NamedTuple):
    name: str
    seed: int
    omit: int

    @property
    def path(self):
        return CACHE / f"{self.name}-{self.seed}-{self.omit}.pt"


def temperature(scores, y):
    grid = torch.linspace(0.4, 3, 53)
    loss = torch.stack([F.cross_entropy(scores / t, y) for t in grid])
    return float(grid[loss.argmin()])


def selection(job):
    torch.set_num_threads(1)
    rows = models.corpus()
    idx = [i for i, r in enumerate(rows) if r.split == "dev" and r.task != job.omit]
    reader, n = models.fit(models.SETTINGS[job.name], job.seed, job.omit)
    _, scores = models.infer(reader, idx)
    y = torch.tensor([rows[i].task for i in idx])
    t = temperature(scores, y)
    correct = scores.argmax(-1) == y
    motor = y < 10
    place = (y >= 2) & (y < 6)
    torch.save({"weights": reader.state_dict(), "temperature": t}, job.path)
    return dict(
        **job._asdict(),
        train=n,
        dev=len(idx),
        correct=int(correct.sum()),
        motor=int(motor.sum()),
        motor_ok=int(correct[motor].sum()),
        place=int(place.sum()),
        place_ok=int(correct[place].sum()),
        temperature=round(t, 2),
    )


def winners():
    with (OUT / "development.csv").open() as f:
        dev = list(csv.DictReader(f))
    scores = {}
    for name in models.GRID:
        block = [r for r in dev if r["name"] == name]
        if {(int(r["seed"]), int(r["omit"])) for r in block} != set(FOLDS) or len(block) != len(
            FOLDS
        ):
            raise ValueError(f"Incomplete development runs for {name}")
        scores[name] = np.mean(
            [
                (int(r["motor_ok"]) / int(r["motor"]) + int(r["place_ok"]) / int(r["place"])) / 2
                for r in block
            ]
        )
    return sorted(scores, key=scores.get, reverse=True)[:2]


def restore(job):
    payload = torch.load(job.path, weights_only=True)
    cfg = models.SETTINGS[job.name]
    reader = models.Reader(models.table(cfg.backbone).size(-1), cfg)
    reader.load_state_dict(payload["weights"])
    return reader.eval(), payload["temperature"]


def ece(p, correct):
    confidence, ids = p.max(-1)
    bins = (confidence * 10).long().clamp_max(9)
    diff = torch.bincount(bins, weights=confidence - correct.float(), minlength=10)
    return round(float(diff.abs().sum()) / len(ids), 6)


def measure(z, logits, centers, y, pairs, t, ix):
    correct = logits.argmax(-1) == y
    sims = z @ centers.T
    raw = logits[ix].softmax(-1)
    p = (logits[ix] / t).softmax(-1)
    selected = torch.zeros(len(y), dtype=torch.bool)
    selected[ix] = True
    a, b = pairs[selected[pairs].any(1)].T
    rank = (sims[a, y[a]] + sims[b, y[b]]) > (sims[a, y[b]] + sims[b, y[a]])
    return {
        "n": len(ix),
        "correct": int(correct[ix].sum()),
        "retrieved": int((sims[ix].argmax(-1) == y[ix]).sum()),
        "pairs": len(a),
        "both": int((correct[a] & correct[b]).sum()),
        "rank": int(rank.sum()),
        "raw_ece": ece(raw, correct[ix]),
        "ece": ece(p, correct[ix]),
        "nll": round(float(F.cross_entropy(logits[ix] / t, y[ix])), 6),
    }


def subsets(rows, omit):
    for name, condition in (
        ("all", lambda r: True),
        ("motor", lambda r: r.task < 10),
        ("aliases", lambda r: r.alias),
        ("noun_alias", lambda r: r.noun_alias),
        ("ordinary", lambda r: not r.alias),
        ("indirect_hold", lambda r: r.task < 2 and "i" in r.flags),
        ("negation", lambda r: "n" in r.flags),
        ("correction", lambda r: "c" in r.flags),
        ("typo", lambda r: "t" in r.flags),
        ("omitted", lambda r: r.task == omit),
        ("omitted_alias", lambda r: r.task == omit and r.alias),
        ("seen_place", lambda r: r.task in OMISSIONS and r.task != omit),
        ("non_slot", lambda r: r.task >= 8),
        ("sequence", lambda r: r.task in (8, 9)),
        ("drawer", lambda r: r.task in (10, 11)),
        ("relative", lambda r: r.task in (12, 13)),
        ("ambiguous", lambda r: r.task in (14, 15)),
        ("ordered_touch", lambda r: r.task in (16, 17)),
        ("verb_twins", lambda r: r.twin[4:5] in ("J", "K")),
    ):
        ids = [i for i, r in enumerate(rows) if condition(r)]
        if ids:
            yield name, ids
    for author in sorted({r.author for r in rows}):
        yield author, [i for i, r in enumerate(rows) if r.author == author]


@torch.inference_mode()
def legacy(job, ids, canonical):
    old = probe.load("linear", job.seed, job.omit, bank.SIZES[-1])
    z = old.encoder(models.table("small")[ids])
    centers = old.encoder(models.table("small")[canonical[:10]])
    # Constrain the old decoder to the ten supported desk commands.
    columns = old.decode(z)
    scores = sum(v[:, target] for v, target in zip(columns, bank.LABELS[:10].T, strict=True))
    return z, scores, centers


@torch.inference_mode()
def evaluate(job):
    torch.set_num_threads(1)
    rows = models.corpus()
    old = job.name == "legacy"
    ids = [i for i, r in enumerate(rows) if r.split == "test" and (not old or r.task < 10)]
    test = [rows[i] for i in ids]
    y = torch.tensor([r.task for r in test])
    canon = list(range(len(rows), len(rows) + len(CANON)))
    if old:
        z, logits, centers = legacy(job, ids, canon)
        dev = [
            i for i, r in enumerate(rows) if r.split == "dev" and r.task < 10 and r.task != job.omit
        ]
        t = temperature(legacy(job, dev, canon)[1], torch.tensor([rows[i].task for i in dev]))
    else:
        reader, t = restore(job)
        z, logits = models.infer(reader, ids)
        centers = models.infer(reader, canon)[0]
    results = []
    pairs = models.twins(test)
    for name, ix in subsets(test, job.omit):
        results.append(
            dict(**job._asdict(), subset=name, **measure(z, logits, centers, y, pairs, t, ix))
        )
    return results


def launch(workers):
    with ProcessPoolExecutor(workers) as pool:
        jobs = [Job(k, s, o) for s, o in FOLDS for k in models.SETTINGS]
        results = []
        for i, r in enumerate(pool.map(selection, jobs), 1):
            results.append(r)
            if i % len(models.SETTINGS) == 0:
                print(i, "fits", flush=True)
        write(OUT / "development.csv", results)
        print("Selected", winners(), flush=True)
        jobs.extend(Job("legacy", s, o) for s, o in FOLDS)
        write(OUT / "offline.csv", [r for group in pool.map(evaluate, jobs) for r in group])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    launch(parser.parse_args().workers)
