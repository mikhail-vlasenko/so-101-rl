"""Independent desk evaluation with the original layouts and deadlines.

Every new test utterance gets one layout per bank. Reuse a layout only
after exhausting the 64 starts. The original 64 reserved forms and literal
bank remain separate. Perturbations use the original reserved instructions.
Rows with a failed or early signal never terminate an episode.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.followup import bank
from mini_workbench.followup.evaluate import Case, Rollout
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.runs import layout_seed, write
from research.transfer_review import FRESH

from . import models, motor
from .data import CANON, NAMES, OUT
from .offline import FOLDS, Job, legacy, restore, temperature

STRESS = (
    "wrong_item",
    "wrong_side",
    "dark",
    "blank",
    "table_patch",
    "decoy",
    "brick_patch",
    "miss",
    "tray",
)
FIELDS = (
    "n",
    "win",
    "wrong",
    "opposite",
    "grasp",
    "lift",
    "prefix",
    "fire",
    "valid",
    "early",
    "lost",
    "regrasp",
)


def measure(b, ix):
    counts = b.summary(ix)
    return {k: counts[k] for k in FIELDS}


def dense_inputs(reader, first, test):
    ordered = models.infer(reader, range(first, first + bank.prompts()[:10].size))[0]
    original = ordered.reshape(10, -1, models.DIM)
    test_x, logits = models.infer(reader, test)
    return original, test_x, logits


def inputs(job):
    rows = models.corpus()
    test = [i for i, r in enumerate(rows) if r.split == "test" and r.task < 10]
    first = len(rows) + len(CANON)
    if job.name == "legacy":
        original = bank.features()[:10]
        test_x = models.table("small")[test]
        canon = list(range(len(rows), first))
        dev = [
            i for i, r in enumerate(rows) if r.split == "dev" and r.task < 10 and r.task != job.omit
        ]
        prior = legacy(job, dev, canon)[1]
        t = temperature(prior, torch.tensor([rows[i].task for i in dev]))
        logits = legacy(job, test, canon)[1]
    else:
        reader_job = job._replace(name=motor.SWAPS[job.name]) if job.name in motor.SWAPS else job
        reader, t = restore(reader_job)
        original, test_x, logits = dense_inputs(reader, first, test)
    return original, test_x, [rows[i] for i in test], (logits / t).softmax(-1).numpy()


def speaker_rollout(job, policy, layout, x, rows):
    cases = []
    ids = []
    rng = np.random.default_rng([layout, 911])
    for task in bank.MOTOR_TASKS:
        ix = rng.permutation([i for i, r in enumerate(rows) if r.task == task])
        for start in range(0, len(ix), 64):
            cases.append(Case(task))
            ids.extend(ix[start : start + 64])
            ids.extend([-1] * max(0, 64 + start - len(ix)))
    ids = np.asarray(ids)
    b = Rollout(layout, cases, job.omit)
    # A single text lookup independent of task. Padding is scored nowhere.
    b.forms = np.maximum(ids, 0)
    b.run(policy, x[None].expand(10, -1, -1))
    return b, ids


def score(job):
    torch.set_num_threads(1)
    original, x, rows, posterior = inputs(job)
    policy = motor.load(job)
    return assess(job, policy, original, x, rows, posterior)


def assess(job, policy, original, x, rows, posterior):
    outcomes, stresses, drops, diagnoses = [], [], [], []
    prompts = []
    for layout in (layout_seed(job.seed), FRESH):
        meta = dict(**job._asdict(), layout=layout)

        def add(b, label, task, ix, meta=meta):
            if len(ix):
                outcomes.append(dict(**meta, subset=label, task=NAMES[task], **measure(b, ix)))

        b, ids = speaker_rollout(job, policy, layout, x, rows)
        for task in bank.MOTOR_TASKS:
            valid = np.flatnonzero((ids >= 0) & (b.env.requests == task))
            add(b, "speakers", task, valid)
            if task == job.omit or task < 2:
                for i in valid:
                    index = ids[i]
                    item = rows[index]
                    counts = measure(b, slice(i, i + 1))
                    prompts.append(
                        (
                            item,
                            int(posterior[index].argmax() == task),
                            counts["win"],
                            counts["wrong"],
                        )
                    )
            if task == job.omit:
                # Retrospective stratification only. Neither confidence nor
                # the attribute decoder influences any action or stop.
                p = posterior[ids[valid]]
                right = p.argmax(1) == task
                confident = p.max(1) >= 0.90
                for condition, mask in (
                    ("decoded", right),
                    ("misread", ~right),
                    ("confident", confident),
                ):
                    diagnoses.append(
                        dict(
                            **meta,
                            condition=condition,
                            exact=int(right[mask].sum()),
                            **measure(b, valid[mask]),
                        )
                    )
            for label, predicate in (
                ("aliases", lambda r: r.alias),
                ("noun_alias", lambda r: r.noun_alias),
                ("ordinary", lambda r: not r.alias),
                ("indirect", lambda r: "i" in r.flags and r.task < 2),
                ("negation", lambda r: "n" in r.flags),
                ("correction", lambda r: "c" in r.flags),
            ):
                ix = [i for i in valid if predicate(rows[ids[i]])]
                add(b, label, task, ix)
        for test in ("clean", "literal"):
            b = Rollout(layout, [Case(i, test) for i in bank.MOTOR_TASKS], job.omit)
            b.run(policy, original)
            for task in bank.MOTOR_TASKS:
                ix = np.arange(b.env.n)[b.group(task)]
                add(b, "reserved" if test == "clean" else "literal", task, ix)
                if test == "clean":
                    add(b, "novel", task, ix[b.forms[ix] % 4 == 3])
        # Repeat the exact troublesome hold question on every matched start.
        b = Rollout(layout, [Case(0)], job.omit)
        b.forms[:] = bank.SIZES[-1]
        b.run(policy, original)
        add(b, "off_table", 0, np.arange(b.env.n))
        b = Rollout(layout, [Case(job.omit, s) for s in STRESS], job.omit).run(policy, original)
        for i, case in enumerate(STRESS):
            stresses.append(dict(**meta, condition=case, **measure(b, b.group(i))))
        b = Rollout(layout, [Case(job.omit)], job.omit)
        clock = DropClock(b.env.n, "halfway")
        b.run(policy, original, drop=clock)
        drops.append(dict(**meta, **clock.counts()))
    return {
        "motor": outcomes,
        "stress": stresses,
        "slip": drops,
        "diagnosis": diagnoses,
        "prompts": prompts,
        "name": job.name,
    }


def export(results):
    for name in ("motor", "stress", "slip", "diagnosis"):
        write(OUT / f"{name}.csv", [r for group in results for r in group[name]])
    pooled = defaultdict(Counter)
    for group in results:
        for item, decoded, win, wrong in group["prompts"]:
            counts = pooled[item]
            name = group["name"]
            counts[name + "_n"] += 1
            counts[name + "_decoded"] += decoded
            counts[name + "_win"] += win
            counts[name + "_wrong"] += wrong
    rows = []
    for item, counts in pooled.items():
        rows.append(
            dict(
                author=item.author,
                task=NAMES[item.task],
                flags=item.flags,
                alias=int(item.alias),
                twin=item.twin,
                text=item.text,
                **dict(sorted(counts.items())),
            )
        )
    write(OUT / "prompts.csv", rows)


if __name__ == "__main__":
    names = ["legacy", *motor.SWAPS, *motor.candidates()]
    with ProcessPoolExecutor(6) as pool:
        export(list(pool.map(score, [Job(k, s, o) for s, o in FOLDS for k in names])))
