"""Rescore hold → omitted placement. Switch at the first accepted signal.

Each verifier sees its own resulting trajectory. Deduplicate identical
(layout row, switch tick) states across threshold choices. Transfer the
grip and previous action exactly. Both recurrent states start fresh for
prompt two. False first signals still cause switches but never get credit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.followup.evaluate import Case, Snapshot
from mini_workbench.followup.task import Trial
from mini_workbench.followup.train import load
from mini_workbench.transfer.commands import ITEM
from mini_workbench.transfer.runs import write

from .audit import Panel, crossings, decisions, select
from .collect import policies, read
from .text import OUT, texts
from .traces import TEST, Stream, test_stream


def resume(first, target, switches):
    """Replay physical actions to capture the state before the next action."""
    rows, ticks = switches.T
    layout = first.env.layout.take(rows)
    source = Trial(layout, first.env.requests[rows])
    state = Snapshot(len(rows))
    previous = np.zeros((len(rows), 4), "f")
    state.save(source, previous, ticks == 0)
    for tick, actions in enumerate(first.actions, 1):
        previous = actions[rows]
        source.step(previous, np.zeros(len(rows)), 0)
        state.save(source, previous, ticks == tick)
    text = target.text[rows]
    second = Stream(layout, target.env.requests[rows], text, text, target.tests[rows], 0)
    state.restore(second.env, second.prev, slice(None))
    return second


def score(job):
    torch.set_num_threads(1)
    original, extra = texts()
    actor, _ = load(job)
    dev = read(job, "dev")
    panel = Panel(job, dev.inputs)
    rules = {
        model: select(p, dev.labels.complete.numpy()) for model, p in panel.predict(dev).items()
    }
    results = []
    for layout in TEST:
        hold = int(ITEM[job.omit])
        first = test_stream(job, original, extra, layout, [Case(hold)])
        target = test_stream(job, original, extra, layout, [Case(job.omit)])
        trace = first.run(actor)[0]
        p1 = panel.predict(trace)
        times = {(m, k): crossings(p1[m], rule) for m in rules for k, rule in rules[m].items()}
        switches = np.unique(
            np.vstack(
                [np.column_stack((np.flatnonzero(t >= 0), t[t >= 0])) for t in times.values()]
            ),
            axis=0,
        )
        by_pair = {tuple(pair): i for i, pair in enumerate(switches)}
        if len(switches):
            second = resume(first, target, switches)
            after = second.run(actor, continue_after=True)[0]
            p2 = panel.predict(after)
        for (model, mode), tick in times.items():
            a = decisions(tick, trace.labels.complete.numpy())
            row = {
                "run": job.run,
                "layout": layout,
                "model": model,
                "mode": mode,
                "n": len(tick),
                "held": a["win"].sum(),
                "sent": a["fire"].sum(),
                "valid": a["valid"].sum(),
                "dropped": 0,
                "delivery": 0,
                "clean": 0,
                "second": 0,
                "approved": 0,
                "invalid_chain": 0,
                "confirmed": 0,
            }
            if a["fire"].any():
                ix = np.array([by_pair[(i, tick[i])] for i in np.flatnonzero(a["fire"])])
                valid = a["valid"][a["fire"]]
                b = decisions(
                    crossings(p2[model][ix], rules[model][mode]), after.labels.complete.numpy()[ix]
                )
                clean = valid & b["win"] & ~second.first_loss[ix] & ~second.unstable[ix]
                row.update(
                    dropped=(valid & second.first_loss[ix]).sum(),
                    delivery=(valid & b["win"]).sum(),
                    clean=clean.sum(),
                    second=b["fire"].sum(),
                    approved=(valid & b["valid"]).sum(),
                    invalid_chain=(b["fire"] & ~(valid & b["valid"])).sum(),
                    confirmed=(clean & b["valid"]).sum(),
                )
            results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        write(OUT / "chains.csv", [r for group in pool.map(score, policies()) for r in group])
