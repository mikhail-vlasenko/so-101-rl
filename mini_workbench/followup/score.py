"""Run paired audit on every final fit. One test sentence per layout and task.

The second prompt starts from the captured physical state at decision time,
including any residual offset and the last action. Compare an oracle trigger with
learned handoffs that reset or preserve the GRU. Never give credit for rows without a valid first decision.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import torch

from mini_workbench.transfer.commands import ITEM
from mini_workbench.transfer.desk import HORIZON
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.runs import layout_seed, write
from research.transfer_review import FRESH

from . import probe
from .bank import MOTOR_TASKS, NAMES, OUT, SIZES, SLICES, features
from .evaluate import PHASES, STRESSES, THRESHOLD, Case, Rollout, decoded_slots
from .train import jobs, load, slots


def chaining(policy, codes, job, layout, kind, source, hold):
    rows = source.group(hold)
    second = Rollout(layout, [Case(job.omit)], job.omit)
    first = source.env.first[rows]
    reached = (first > 0) & (first <= HORIZON)
    if kind in ("gate", "carry_memory"):
        sent = source.gate.tick[rows] >= 0
        valid = source.gate.valid[rows]
    else:
        sent = valid = reached
    snapshot = source.snapshots["oracle" if kind == "oracle" else "gate"]
    snapshot.restore(second.env, second.prev, rows)
    hidden = snapshot.history[rows] if kind == "carry_memory" else None
    second.run(policy, codes, hidden=hidden)
    delivered = valid & (second.env.first > 0) & (second.env.first <= HORIZON)
    clean = delivered & ~second.lost_load & ~second.lost & ~second.regrasp
    return {
        "trigger": kind,
        "n": len(valid),
        "held": reached.sum(),
        "sent": sent.sum(),
        "valid": valid.sum(),
        "delivered": delivered.sum(),
        "dropped": (valid & second.lost_load).sum(),
        "clean": clean.sum(),
        "fire2": (valid & (second.gate.tick >= 0)).sum(),
        "accepted": (valid & second.gate.valid).sum(),
        "clean_accepted": (clean & second.gate.valid).sum(),
    }


def calibration(b):
    pred = b.prob.astype(np.float64)
    bins = np.minimum((pred * 10).astype(int), 9)
    for i in range(10):
        rows = bins == i
        yield {
            "bin": i,
            "n": rows.sum(),
            "positive": b.truth[rows].sum(),
            "sum_p": round(pred[rows].sum(), 5),
        }


def failures(b, rows):
    p = b.prob[rows]
    for phase, mask in b.negative.items():
        selected = mask[rows]
        if selected.any():
            yield {
                "phase": phase,
                "negative": selected.sum(),
                "fp": (p[selected] > THRESHOLD).sum(),
                "exposures": selected.any(1).sum(),
                "fired": (
                    (selected & (b.gate.tick[rows, None] == np.arange(HORIZON + 1))).any(1)
                ).sum(),
            }


def score(job):
    torch.set_num_threads(1)
    policy, seconds = load(job)
    x = features()
    inputs = {"text": x}
    if policy.cfg.language == "slots":
        reader = probe.load("linear", job.seed, job.omit, SIZES[-1])
        inputs = {
            "exact": slots()[:, None].expand(-1, x.shape[1], -1),
            "text": decoded_slots(reader, x),
        }
    run = dict(
        run=job.run,
        name=job.name,
        seed=job.seed,
        omit=NAMES[job.omit],
        seconds=seconds,
        **asdict(policy.cfg),
    )
    out = {
        "runs": [run],
        "commands": [],
        "lexicon": [],
        "distance": [],
        "controls": [],
        "deadlines": [],
        "chaining": [],
        "calibration": [],
        "phases": [],
    }
    hold = int(ITEM[job.omit])
    for layout in (layout_seed(job.seed), FRESH):
        for mode, codes in inputs.items():
            case = {"run": job.run, "layout": layout, "input": mode}
            for test in ("clean", "literal"):
                if test == "literal" and mode == "exact":
                    continue
                b = Rollout(layout, [Case(i, test) for i in MOTOR_TASKS], job.omit).run(
                    policy, codes
                )
                for i in MOTOR_TASKS:
                    rows = b.group(i)
                    info = dict(**case, test=test, task=NAMES[i])
                    out["commands"].append(dict(**info, **b.summary(rows)))
                    if test == "clean" and i == job.omit:
                        far = b.env.start_xy[rows, 1] > 0
                        for label, mask in (("near", ~far), ("far", far)):
                            selected = np.arange(b.env.n)[rows][mask]
                            metric = b.summary(selected)
                            out["distance"].append(
                                dict(
                                    **case,
                                    distance=label,
                                    **{
                                        k: metric[k]
                                        for k in ("n", "grasp", "wrong", "opposite", "over", "win")
                                    },
                                )
                            )
                    if mode == "text" and test == "clean":
                        for j, name in enumerate(SLICES):
                            sel = np.arange(b.env.n)[rows][b.forms[rows] % 4 == j]
                            counts = b.summary(sel)
                            out["lexicon"].append(
                                dict(
                                    **info,
                                    lexicon=name,
                                    **{
                                        k: counts[k] for k in ("n", "win", "wrong", "fire", "valid")
                                    },
                                )
                            )
                if test != "clean":
                    continue
                out["phases"].extend(dict(**case, test=test, **r) for r in failures(b, slice(None)))
                out["calibration"].extend(dict(**case, **r) for r in calibration(b))
                for kind in ("gate", "carry_memory", "oracle"):
                    row = chaining(policy, codes, job, layout, kind, b, hold)
                    out["chaining"].append(dict(**case, **row))
            stress = [
                Case(hold if t in ("place_for_hold", "open_hold") else job.omit, t)
                for t in STRESSES
            ]
            b = Rollout(layout, stress, job.omit).run(policy, codes)
            for i, c in enumerate(stress):
                rows = b.group(i)
                out["controls"].append(
                    dict(**case, test=c.test, task=NAMES[c.task], **b.summary(rows))
                )
                if c.test in (
                    "rim",
                    "open_hold",
                    "hold_for_place",
                    "place_for_hold",
                    "wrong_item",
                    "wrong_side",
                ):
                    out["phases"].extend(dict(**case, test=c.test, **r) for r in failures(b, rows))
            for phase in PHASES:
                b = Rollout(layout, [Case(job.omit)], job.omit)
                clock = DropClock(b.n, phase)
                b.run(policy, codes, drop=clock)
                out["deadlines"].append(
                    dict(
                        **case,
                        phase=phase,
                        **clock.counts(),
                        wrong=b.events["wrong"].sum(),
                        valid=b.gate.valid.sum(),
                        fire=(b.gate.tick >= 0).sum(),
                    )
                )
    return out


def export(results):
    OUT.mkdir(parents=True, exist_ok=True)
    for key in results[0]:
        write(OUT / f"{key}.csv", [r for group in results for r in group[key]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        export(list(pool.map(score, jobs())))
