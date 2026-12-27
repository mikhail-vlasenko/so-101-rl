"""Isolate writing quality under the exact historical 3,120-example protocol.

Replace only the 240 examples for each of nine supported motor intentions.
The four color requests, frozen features, task frequency, optimization and
strict four-field decoder stay fixed. No new-only tasks reach these probes.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.followup import bank, probe
from mini_workbench.transfer.runs import write

from . import models
from .data import OUT
from .offline import FOLDS, subsets


def swap(original, rows, vectors, seed, omit):
    x = original[:, : bank.SIZES[-1]].clone()
    rng = np.random.default_rng([seed, 749])
    for task in bank.MOTOR_TASKS:
        if task == omit:
            continue
        eligible = [i for i, r in enumerate(rows) if r.split == "train" and r.task == task]
        chosen = rng.choice(eligible, x.shape[1], replace=False)
        x[task] = vectors[chosen]
    return x


@torch.inference_mode()
def measure(reader, x, y, ix):
    pred = reader.predict(x[ix])
    ok = pred == bank.LABELS[y[ix]]
    return {
        "n": len(ix),
        "exact": int(ok.all(1).sum()),
        "verb": int(ok[:, 0].sum()),
        "item": int(ok[:, 1].sum()),
        "destination": int(ok[:, 2].sum()),
        "order": int(ok[:, 3].sum()),
    }


def score(fold):
    torch.set_num_threads(1)
    seed, omit = fold
    rows = models.corpus()
    features = models.table("small")
    original = bank.features()
    updated = swap(original, rows, features, seed, omit)
    ids = [i for i, r in enumerate(rows) if r.split == "test" and r.task < 10]
    y = torch.tensor([rows[i].task for i in ids])
    test = features[ids]
    cases = [
        (name, test, y, ix)
        for name, ix in subsets([rows[i] for i in ids], omit)
        if name
        in ("motor", "omitted", "aliases", "indirect_hold", "negation", "sequence", "noun_alias")
    ]
    reserved = original[:10, bank.SIZES[-1] :]
    n = reserved.size(1)
    tasks = torch.arange(10).repeat_interleave(n)
    reserved = reserved.flatten(0, 1)
    placement = np.flatnonzero(tasks.numpy() == omit)
    cases.extend(
        [
            ("reserved", reserved, tasks, np.arange(len(tasks))),
            ("reserved_omit", reserved, tasks, placement),
            ("novel_omit", reserved, tasks, placement[3::4]),
        ]
    )
    results = []
    for kind in ("linear", "mlp"):
        old = probe.load(kind, seed, omit, bank.SIZES[-1])
        new = probe.train(kind, seed, omit, bank.SIZES[-1], updated)
        for label, model in (("old", old), ("replace", new)):
            for name, x, target, ix in cases:
                results.append(
                    dict(
                        kind=kind,
                        seed=seed,
                        omit=omit,
                        corpus=label,
                        subset=name,
                        **measure(model, x, target, ix),
                    )
                )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        write(OUT / "replacement.csv", [r for group in pool.map(score, FOLDS) for r in group])
