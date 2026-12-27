"""Fresh paired layouts for everyday requests, with the independent desk judge.

The solver sees precomputed 24-D text directions only. Use each of eight
primary frames eight times per layout bank and each of four secondary frames
sixteen times. Score each prior speaker example once per bank. The historical
skip reference uses its original BGE-small reader on these same prompts.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from mini_workbench.followup import bank, train
from mini_workbench.followup.evaluate import Case, Rollout
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.desk import HORIZON, layouts
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, write
from mini_workbench.transfer.sensors import PATCHES

from .fit import Job, features, jobs, load
from .task import CORE, INTENTS, ITEM, NAMES, OUT, SIDE, TASKS, VERB, Everyday, guide
from .text import PLAIN, TOTAL, TRAIN

LAYOUTS = (52391, 92723)
STRESS = (
    "wrong_item",
    "wrong_side",
    "dark",
    "blank",
    *PATCHES,
    "miss",
    "tray",
)
FIELDS = (
    "n",
    "win",
    "wrong",
    "grasp",
    "lift",
    "released",
    "opposite",
    "fire",
    "valid",
    "early",
    "lost",
)
PAIRS = (
    ("hover", "touch"),
    ("grip", "hold"),
    ("hold", "return"),
    ("front", "return"),
    ("carry", "place"),
)


def key(job):
    return {"name": job.name, "seed": job.seed, "omit": job.omit}


def info(job, task):
    return {
        "task": NAMES[task],
        "action": VERB[task],
        "heldout": int(job.missing[task]),
    }


def started(layout, cases, omit, offset, count, *, trial=Everyday):
    rollout = Rollout(layout, cases, omit, trial=trial)
    rollout.forms = offset + (rollout.forms - bank.SIZES[-1]) % count
    return rollout


def stats(b, ix):
    d = b.summary(ix)
    return {k: d[k] for k in FIELDS} | {"end": b.truth[ix, -1].sum()}


def contrasts(tasks):
    # Pair different goals on exactly the same layout. Truth at tick 40
    # excludes accidental transient matches on a shared motion prefix.
    for a, c in PAIRS:
        for first in tasks:
            if VERB[first] == a:
                second = INTENTS.index((c, ITEM[first], SIDE[first]))
                if second in tasks:
                    yield a + "_" + c, first, second
    for first in tasks:
        if SIDE[first] == 0:
            yield VERB[first] + "_sides", first, first + 1


def pairs(b, meta, tasks):
    for kind, i, j in contrasts(tasks):
        a = b.truth[b.group(i)]
        c = b.truth[b.group(j)]
        yield dict(
            **meta,
            contrast=kind,
            first=NAMES[i],
            second=NAMES[j],
            n=len(a),
            both=(a.any(1) & c.any(1)).sum(),
            end=(a[:, -1] & c[:, -1]).sum(),
        )


@torch.inference_mode()
def score(job, loader=load):
    torch.set_num_threads(1)
    old = job.backbone == "legacy"
    if old:
        policy, _ = train.load(train.Job("skip", job.seed, job.omit))
        x, speaker_ids = features("small")
        z = x
    else:
        policy, reader, x, speaker_ids = loader(job)
        z = reader(x)
        pred = reader.scores(z)[:, : len(job.tasks)].argmax(1).numpy()
    main = len(TASKS) * TOTAL
    codes = z[:main].reshape(len(TASKS), TOTAL, -1)
    speakers = z[main:][None].expand(len(CORE), -1, -1)
    out = {table: [] for table in ("commands", "pairs", "stress", "slip", "language")}
    cases = [Case(i) for i in job.tasks]
    if not old:
        for task in job.tasks:
            for split, start, stop in (
                ("literal", 0, 1),
                ("ordinary", TRAIN, TRAIN + PLAIN),
                ("natural", TRAIN + PLAIN, TOTAL - 1),
                ("contrast", TOTAL - 1, TOTAL),
            ):
                indices = np.arange(start, stop) + task * TOTAL
                out["language"].append(languages(job, task, split, indices, pred))
            if task in CORE:
                indices = main + np.flatnonzero(speaker_ids == task)
                out["language"].append(languages(job, task, "speaker", indices, pred))
    for layout in LAYOUTS:
        meta = dict(**key(job), layout=layout)
        ordinary = started(layout, cases, job.omit, TRAIN, PLAIN).run(policy, codes)
        out["pairs"].extend(pairs(ordinary, meta, job.tasks))
        for task in job.tasks:
            ix = np.arange(ordinary.env.n)[ordinary.group(task)]
            row = dict(**meta, **info(job, task), split="ordinary", **stats(ordinary, ix))
            out["commands"].append(row)
        varied = started(layout, cases, job.omit, TRAIN + PLAIN, TOTAL - TRAIN - PLAIN).run(
            policy, codes
        )
        for task in job.tasks:
            group = np.arange(varied.env.n)[varied.group(task)]
            hard = varied.forms[group] == TOTAL - 1
            for split, ix in (("natural", group[~hard]), ("contrast", group[hard])):
                out["commands"].append(
                    dict(**meta, **info(job, task), split=split, **stats(varied, ix))
                )
        held = job.omissions
        literal = started(layout, [Case(i) for i in held], job.omit, 0, 1).run(policy, codes)
        for j, task in enumerate(held):
            out["commands"].append(
                dict(**meta, **info(job, task), split="literal", **stats(literal, literal.group(j)))
            )
        b = Rollout(layout, [Case(i) for i in CORE], job.omit, trial=Everyday)
        rng = np.random.default_rng([layout, 139])
        indices = []
        for task in CORE:
            forms = np.flatnonzero(speaker_ids == task)
            ix = rng.choice(b.n, len(forms), replace=False) + task * b.n
            b.forms[b.group(task)] = forms[0]
            b.forms[ix] = forms
            indices.append(ix)
        b.run(policy, speakers)
        for task, ix in enumerate(indices):
            out["commands"].append(dict(**meta, **info(job, task), split="speaker", **stats(b, ix)))
        b = started(layout, [Case(job.omit, test) for test in STRESS], job.omit, TRAIN, PLAIN)
        b.run(policy, codes)
        for i, test in enumerate(STRESS):
            out["stress"].append(dict(**meta, test=test, **stats(b, b.group(i))))
        b = started(layout, [Case(job.omit)], job.omit, TRAIN, PLAIN)
        drop = DropClock(b.env.n, "halfway")
        b.run(policy, codes, drop=drop)
        out["slip"].append(dict(**meta, **drop.counts()))
    return out


def languages(job, task, split, indices, pred):
    chosen = pred[indices]
    return dict(
        **key(job),
        **info(job, task),
        split=split,
        n=len(indices),
        correct=(chosen == task).sum(),
        item=(ITEM[chosen] == ITEM[task]).sum(),
        action_ok=(VERB[chosen] == VERB[task]).sum(),
        side=(SIDE[chosen] == SIDE[task]).sum(),
    )


def references():
    return [Job(s, o, "core", "legacy", False) for s, o in product(INTEGRATION_SEEDS, OMISSIONS)]


def reachability():
    n = 256
    table = layouts(n, np.random.default_rng(151))
    env = Everyday(table.take(np.tile(np.arange(n), len(TASKS))), np.repeat(TASKS, n))
    for _ in range(HORIZON):
        env.step(guide(env), np.zeros(env.n), 0)
    for task in TASKS:
        rows = env.requests == task
        yield {
            "task": NAMES[task],
            "n": n,
            "win": env.win[rows].sum(),
            "end": env.complete[rows].sum(),
            "latest": env.first[rows].max(),
            "failed": env.failed[rows].sum(),
        }


def export(results, directory=OUT):
    if directory == OUT:
        write(OUT / "teacher.csv", list(reachability()))
    for table in results[0]:
        write(directory / f"{table}.csv", [r for group in results for r in group[table]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        export(list(pool.map(score, jobs() + references())))
