"""Confirm execution on fresh paired scenes with the original tray positions.

Compare final weights without changing the reader. Partition by the reader's
actual prediction on the exact utterance used in each rollout. Only this
audit sees the partition. Record matched gains and losses against the
original 48-round actor, including cases where neither policy succeeds.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.followup.evaluate import Case
from mini_workbench.transfer.runs import write

from . import execution, fit, score, summary
from .progress import Tracked
from .task import NAMES, TASKS
from .text import PLAIN, TOTAL, TRAIN

BANKS = (617831, 895003)


def scenes(job, bank):
    cases = [Case(i) for i in TASKS]
    return score.started(bank, cases, job.omit, TRAIN, PLAIN, trial=Tracked)


def actors(job, original):
    yield "extended", original
    for name in execution.METHODS:
        yield name, execution.load(job, name)[0]


@torch.inference_mode()
def audit(job):
    torch.set_num_threads(1)
    original, reader, x, _ = fit.load(job)
    z = reader(x[: len(TASKS) * TOTAL])
    pred = reader.scores(z).argmax(1).numpy().reshape(len(TASKS), TOTAL)
    codes = z.reshape(len(TASKS), TOTAL, -1)
    rows = []
    for bank in BANKS:
        for name, policy in actors(job, original):
            b = scenes(job, bank).run(policy, codes)
            win = b.truth.any(axis=1)
            if name == "extended":
                reference = win
            for j, case in enumerate(b.cases):
                i = case.task
                group = np.arange(b.env.n)[b.group(j)]
                exact = pred[i, b.forms[group]] == i
                for correct in (True, False):
                    ix = group[exact == correct]
                    if not len(ix):
                        continue
                    rows.append(
                        dict(
                            name=name,
                            seed=job.seed,
                            omit=job.omit,
                            layout=bank,
                            decoded=int(correct),
                            **score.info(job, i),
                            **score.stats(b, ix),
                            over=b.events["over"][ix].sum(),
                            lowered=b.env.lowered[ix].sum(),
                            accepted=b.env.valid_release[ix].sum(),
                            raised=b.env.raised[ix].sum(),
                            gained=(win[ix] & ~reference[ix]).sum(),
                            lost_vs_baseline=(~win[ix] & reference[ix]).sum(),
                        )
                    )
    return rows


def summarize():
    """Verify matched trials and changes in wins, then pool within seed."""
    rows = summary.read("execution/confirm")
    baseline = {}
    samples = Counter()
    totals = defaultdict(Counter)
    for row in rows:
        if row["name"] == "extended":
            index = tuple(row[k] for k in ("seed", "omit", "layout", "task", "decoded"))
            baseline[index] = int(row["win"])
    for row in rows:
        name = row["name"]
        index = tuple(row[k] for k in ("seed", "omit", "layout", "task", "decoded"))
        if int(row["win"]) - baseline[index] != int(row["gained"]) - int(row["lost_vs_baseline"]):
            raise ValueError(f"Unpaired score change for {index}")
        samples[name, index[:-1]] += int(row["n"])
        group = (name, row["seed"], row["action"], row["heldout"], row["decoded"])
        totals[group].update(
            {
                k: int(row[k])
                for k in (
                    *score.FIELDS,
                    "end",
                    "over",
                    "lowered",
                    "accepted",
                    "raised",
                    "gained",
                    "lost_vs_baseline",
                )
            }
        )
    for j in execution.jobs():
        for bank in BANKS:
            for task in NAMES:
                index = (str(j.seed), str(j.omit), str(bank), task)
                for name in ["extended", *execution.METHODS]:
                    if samples.pop((name, index)) != 64:
                        raise ValueError(f"Incomplete confirmation for {name} {index}")
    if samples:
        raise ValueError("Unexpected confirmation rows")
    for group, counts in sorted(totals.items()):
        yield (
            dict(zip(("name", "seed", "action", "heldout", "decoded"), group, strict=True)) | counts
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        write(
            execution.RESULTS / "confirm.csv",
            [r for group in pool.map(audit, execution.jobs()) for r in group],
        )
    write(execution.RESULTS / "seeds.csv", list(summarize()))
