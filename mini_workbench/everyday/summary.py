"""Check the experiment grid and pool raw counts within each training seed."""

import csv
from collections import Counter, defaultdict
from itertools import product

from mini_workbench.transfer.runs import write

from .fit import jobs
from .score import FIELDS, LAYOUTS, STRESS, contrasts, key, references
from .task import CORE, NAMES, OUT, VERB
from .text import PLAIN, TOTAL, TRAIN


def read(table):
    with (OUT / f"{table}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def fold(r):
    return r["name"], int(r["seed"]), int(r["omit"])


def partitions(table, fits, layouts=LAYOUTS):
    groups = defaultdict(list)
    for row in read(table):
        layout = int(row["layout"]) if layouts != (None,) else None
        groups[fold(row), layout].append(row)
    if set(groups) != set(product(fits, layouts)):
        raise ValueError(f"Incomplete or unexpected folds in {table}")
    return groups


def verify(rows, fields, expected):
    counts = Counter(tuple(r[k] for k in fields) for r in rows)
    if counts != Counter(expected):
        raise ValueError(f"Missing, duplicated or unexpected entries near {rows[0]}")


def summarize():
    fitted = {fold(key(j)): j for j in jobs()}
    fits = fitted | {fold(key(j)): j for j in references()}
    for (k, _), rows in partitions("runs", fitted, (None,)).items():
        job = fitted[k]
        if len(rows) != 1 or int(rows[0]["tasks"]) != len(job.training):
            raise ValueError(f"Check training scope for {k}")

    speakers = Counter(r["task"] for r in read("requests") if r["split"] == "speaker")
    forms = {"ordinary": PLAIN, "natural": TOTAL - TRAIN - PLAIN - 1, "contrast": 1}
    starts = {"ordinary": 64, "natural": 48, "contrast": 16, "literal": 64}
    groups = defaultdict(Counter)
    for table, grid, layouts in (
        ("commands", fits, LAYOUTS),
        ("language", fitted, (None,)),
        ("analogy", fitted, LAYOUTS),
    ):
        for (k, _), rows in partitions(table, grid, layouts).items():
            job = grid[k]
            missing = job.missing
            expected = []
            for i in job.tasks:
                sizes = forms.copy() if table == "language" else starts.copy()
                if table == "language":
                    sizes["literal"] = 1
                elif not missing[i]:
                    del sizes["literal"]
                if i in CORE:
                    sizes["speaker"] = speakers[NAMES[i]]
                if table == "analogy":
                    sizes = {"compose": 64} if missing[i] else {}
                    if missing[i] and job.anchored:
                        sizes["ideal"] = 64
                for split, n in sizes.items():
                    expected.append((NAMES[i], VERB[i], str(int(missing[i])), split, str(n)))
            field = "source" if table == "analogy" else "split"
            verify(rows, ("task", "action", "heldout", field, "n"), expected)
            for row in rows:
                counts = groups[job.name, job.seed, row[field], row["action"], row["heldout"]]
                if table == "language":
                    counts.update(texts=int(row["n"]), correct=int(row["correct"]))
                else:
                    counts.update({f: int(row[f]) for f in (*FIELDS, "end")})

    for rows in partitions("stress", fits).values():
        verify(rows, ("test", "n"), ((s, "64") for s in STRESS))
    for rows in partitions("slip", fits).values():
        verify(rows, ("n",), [("64",)])
    for (k, _), rows in partitions("pairs", fits).items():
        checks = [(c, NAMES[i], NAMES[j], "64") for c, i, j in contrasts(fits[k].tasks)]
        verify(rows, ("contrast", "first", "second", "n"), checks)

    for (name, seed, split, action, heldout), counts in sorted(groups.items()):
        if split == "literal" and heldout == "0":
            continue  # Positive training form. No physical evaluation.
        yield dict(
            name=name,
            seed=seed,
            split=split,
            action=action,
            heldout=heldout,
            **{k: counts[k] for k in (*FIELDS, "end")},
            texts=counts["texts"] or "",
            correct=counts["correct"] if counts["texts"] else "",
        )


if __name__ == "__main__":
    write(OUT / "seeds.csv", list(summarize()))
