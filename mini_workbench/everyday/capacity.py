"""Paired controller and visual capacity study on the clean everyday desk.

Hold pixel sampling, optimizer, learning-rate schedule, start distributions
and frozen goal encoder fixed. Each actor collects its own corrections.
Score a fixed intermediate step and the final weights on the same two
ordinary-request banks. Never select checkpoints.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from mini_workbench.dataset.motor import actor
from mini_workbench.followup import train
from mini_workbench.followup.policy import BASE_CAPACITY, Capacity
from mini_workbench.transfer.runs import ROUNDS, UPDATES, write

from . import confirm, fit, score
from .task import RUN, TASKS, Everyday, guide
from .text import TOTAL, TRAIN

ROOT = RUN / "capacity"
RESULTS = Path("research/everyday_capacity")
GRID = tuple(
    Capacity(BASE_CAPACITY.hidden * h, BASE_CAPACITY.maps * m) for h, m in product((1, 2), repeat=2)
)


WIDE = GRID[-1]


def folds():
    return [job for job in fit.jobs() if job.scope == "extended"]


def jobs():
    return list(product(folds(), GRID))


def path(job, c, r):
    return ROOT / f"h{c.hidden}-m{c.maps}-{job.seed}-{job.omit}-{r}.pt"


def train_one(pair):
    job, c = pair
    torch.set_num_threads(1)
    x, _ = fit.features(job.backbone)
    reader = fit.language(job, x)
    codes = fit.training_codes(job, reader, x)
    policy = actor(job.seed, TRAIN, c)
    params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    suite = train.Suite(job.training, Everyday, guide, job.rounds)
    start = monotonic()
    for r in train.train_rounds(policy, codes, job.seed, job.omit, suite):
        if r in (ROUNDS, job.rounds):
            row = {
                "seed": job.seed,
                "omit": job.omit,
                "hidden": c.hidden,
                "maps": c.maps,
                "updates": r * UPDATES,
                "parameters": params,
                "seconds": round(monotonic() - start, 3),
            }
            torch.save(
                {"actor": policy.state_dict(), "reader": reader.state_dict(), "run": row},
                path(job, c, r),
            )
            print(row, flush=True)


def checkpoints():
    return [(j, r) for j in folds() for r in (ROUNDS, j.rounds)]


@torch.inference_mode()
def evaluate(checkpoint):
    """Pair all four capacities on the same goals, prompts and scenes."""
    torch.set_num_threads(1)
    job, r = checkpoint
    x, _ = fit.features(job.backbone)
    reader = fit.Reader(x.shape[-1])
    tables = {"runs": [], "commands": [], "pairs": []}
    reference = {}
    for c in GRID:
        saved = torch.load(path(job, c, r), weights_only=True)
        if c == BASE_CAPACITY:
            reader.load_state_dict(saved["reader"])
            z = reader(x[: len(TASKS) * TOTAL])
            codes = z.reshape(len(TASKS), TOTAL, -1)
            predictions = reader.scores(z).argmax(1).numpy().reshape(len(TASKS), TOTAL)
        else:
            for k, t in reader.state_dict().items():
                torch.testing.assert_close(t, saved["reader"][k], rtol=0, atol=0)
        policy = actor(job.seed, TRAIN, c)
        policy.load_state_dict(saved["actor"])
        policy.eval()
        tables["runs"].append(saved["run"])
        for bank in confirm.BANKS:
            meta = {
                "seed": job.seed,
                "omit": job.omit,
                "hidden": c.hidden,
                "maps": c.maps,
                "updates": r * UPDATES,
                "layout": bank,
            }
            b = confirm.scenes(job, bank).run(policy, codes)
            win = b.truth.any(1)
            if c == BASE_CAPACITY:
                reference[bank] = win
            tables["pairs"].extend(score.pairs(b, meta, TASKS))
            for i in TASKS:
                ix = b.group(i)
                correct = predictions[i, b.forms[ix]] == i
                tables["commands"].append(
                    dict(
                        **meta,
                        **score.info(job, i),
                        **score.stats(b, ix),
                        decoded=correct.sum(),
                        decoded_win=(correct & win[ix]).sum(),
                        over=b.events["over"][ix].sum(),
                        accepted=b.env.valid_release[ix].sum(),
                        gained=(win[ix] & ~reference[bank][ix]).sum(),
                        lost_vs_base=(~win[ix] & reference[bank][ix]).sum(),
                    )
                )
    return tables


@torch.inference_mode()
def prior(directory):
    """Optional comparison of historical weights on the current clean scenes."""
    torch.set_num_threads(1)
    for job in folds():
        old = torch.load(directory / job.path.name, weights_only=True)
        x, _ = fit.features(job.backbone)
        reader = fit.Reader(x.shape[1])
        reader.load_state_dict(old["reader"])
        codes = reader(x[: len(TASKS) * TOTAL]).reshape(len(TASKS), TOTAL, -1)
        policy = actor(job.seed, TRAIN)
        policy.load_state_dict(old["actor"])
        for bank in confirm.BANKS:
            b = confirm.scenes(job, bank).run(policy.eval(), codes)
            for i in TASKS:
                yield dict(
                    seed=job.seed,
                    omit=job.omit,
                    layout=bank,
                    **score.info(job, i),
                    **score.stats(b, b.group(i)),
                )


def export(results):
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = [row for tables in results for row in tables["commands"]]
    fields = (
        *score.FIELDS,
        "end",
        "decoded",
        "decoded_win",
        "over",
        "accepted",
        "gained",
        "lost_vs_base",
    )
    grouped = defaultdict(Counter)
    for row in rows:
        group = tuple(row[k] for k in ("hidden", "maps", "updates", "seed", "action", "heldout"))
        grouped[group].update({k: int(row[k]) for k in fields})
    seeds = []
    for (h, m, u, s, a, o), counts in sorted(grouped.items()):
        base = grouped[(*BASE_CAPACITY, u, s, a, o)]
        if counts["win"] - base["win"] != counts["gained"] - counts["lost_vs_base"]:
            raise ValueError(f"Unpaired {h} {m} {u} {s} {a} {o}")
        seeds.append(dict(hidden=h, maps=m, updates=u, seed=s, action=a, heldout=o, **counts))
    score.export(results, RESULTS)
    write(RESULTS / "seeds.csv", seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--prior", type=Path, help="Existing e6f4c88 everyday checkpoint directory")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(train_one, jobs()))
        export(list(pool.map(evaluate, checkpoints())))
    if args.prior is not None:
        write(RESULTS / "prior.csv", list(prior(args.prior)))
