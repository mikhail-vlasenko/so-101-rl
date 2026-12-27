"""Audit displacement of errors onto the closest seen commands.

Each of the same test placements changes status across omission folds.
Group by which attribute it shares with the missing combination. A high
recall for that combination is suspect if an actor maps both objects
to the missing one, especially when their names were unseen.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.runs import write

from . import models
from .data import OUT
from .offline import FOLDS, Job, measure, restore, temperature

READERS = (
    "small",
    "base",
    "res",
    "matched",
    "position",
    "position_joint",
    "position_matched",
    "attention_distill",
    "position_contrast",
)


# Post-hoc checks only. No exploratory fit can enter motor selection.
EXTRA = {
    "base_ce": replace(models.GRID["base"], loss="ce"),
    "base_matched": replace(models.GRID["base"], loss="matched"),
    "base_partial": replace(models.GRID["base"], loss="partial"),
    "position_ce": replace(models.POSITION, loss="ce"),
    "position_partial": replace(models.POSITION, loss="partial"),
}


def partition(y, omit):
    item = models.ITEMS[y] == models.ITEMS[omit]
    side = models.FAMILIES[y] == models.FAMILIES[omit]
    return {
        "omitted": item & side,
        "same_side": ~item & side,
        "same_item": item & ~side,
        "neither": ~item & ~side,
    }


def score(fold):
    torch.set_num_threads(1)
    seed, omit = fold
    rows = models.corpus()
    ix = [i for i, r in enumerate(rows) if r.split == "test" and r.task in OMISSIONS]
    y = torch.tensor([rows[i].task for i in ix])
    novel = torch.tensor([rows[i].noun_alias for i in ix])
    result = []
    exploratory = []
    test = [i for i, r in enumerate(rows) if r.split == "test"]
    dev = [i for i, r in enumerate(rows) if r.split == "dev" and r.task != omit]
    pairs = models.twins([rows[i] for i in test])
    target = torch.tensor([rows[i].task for i in test])
    for name in (*READERS, *EXTRA):
        if name in EXTRA:
            reader, _ = models.fit(EXTRA[name], seed, omit)
            z, logits = models.infer(reader, test)
            centers = models.infer(reader, range(len(rows), len(rows) + len(models.TASKS)))[0]
            t = temperature(models.infer(reader, dev)[1], torch.tensor([rows[i].task for i in dev]))
            for subset, indices in (
                ("all", list(range(len(test)))),
                ("motor", torch.where(target < 10)[0].tolist()),
                ("noun_alias", [j for j, i in enumerate(test) if rows[i].noun_alias]),
            ):
                exploratory.append(
                    dict(
                        name=name,
                        seed=seed,
                        omit=omit,
                        subset=subset,
                        **measure(z, logits, centers, target, pairs, t, indices),
                    )
                )
        else:
            reader, _ = restore(Job(name, seed, omit))
        pred = models.infer(reader, ix)[1].argmax(1)
        for group, mask in partition(y, omit).items():
            for label, is_new in (("noun_alias", novel), ("other", ~novel)):
                keep = mask & is_new
                estimate = pred[keep]
                actual = y[keep]
                result.append(
                    {
                        "name": name,
                        "seed": seed,
                        "omit": omit,
                        "relation": group,
                        "wording": label,
                        "n": len(estimate),
                        "correct": int((actual == estimate).sum()),
                        "predicted_omit": int((estimate == omit).sum()),
                        "wrong_item": int((models.ITEMS[estimate] != models.ITEMS[actual]).sum()),
                    }
                )
    return result, exploratory


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        audits, extra = zip(*pool.map(score, FOLDS), strict=True)
        write(OUT / "bias.csv", [r for group in audits for r in group])
        write(OUT / "partial.csv", [r for group in extra for r in group])
