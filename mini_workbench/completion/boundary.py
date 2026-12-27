"""Replay motor policies at matched offsets from the rim on new layouts.

A policy generates the actions on an unperturbed scene. Pair first releases
inside and outside the same edge. Score only pairs with identical observed
motor feedback and divergent physical outcomes. Count exclusions explicitly.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.followup.evaluate import Case
from mini_workbench.followup.train import Job, load
from mini_workbench.transfer.runs import write

from .audit import FIXED, Panel, crossings, decisions
from .collect import policies
from .rim import MARGINS
from .text import OUT, texts
from .traces import test_stream

LAYOUT = 92476


def score(job):
    torch.set_num_threads(1)
    original, extra = texts()
    rows = []
    for policy in ("loaded", "skip"):
        motor, _ = load(Job(policy, job.seed, job.omit))
        clean = test_stream(job, original, extra, LAYOUT, [Case(job.omit)])
        nominal = clean.run(motor)[0]
        if policy == "loaded":
            panel = Panel(job, nominal.inputs)
        for mm in MARGINS:
            traces = []
            for case in ("inside", "outside"):
                twin = test_stream(job, original, extra, LAYOUT, [Case(job.omit, case)])
                twin.rim_mm = mm
                traces.append(twin.run(motor, replay=clean.actions)[0])
            yes, no = traces
            torch.testing.assert_close(yes.affected, no.affected)
            matched = (yes.inputs.motor == no.inputs.motor).all((1, 2))
            eligible = (
                yes.affected & matched & yes.labels.complete.any(1) & ~no.labels.complete.any(1)
            )
            a, b = map(panel.predict, traces)
            for model in ("actor", "guard32", "guard64", "dot_gate", "reader_dot", "blind"):
                good = decisions(crossings(a[model], FIXED), yes.labels.complete.numpy())["valid"]
                false = crossings(b[model], FIXED) >= 0
                valid = eligible.numpy()
                rows.append(
                    {
                        "run": job.run,
                        "actor": policy,
                        "layout": LAYOUT,
                        "mm": mm,
                        "model": model,
                        "starts": len(valid),
                        "exposed": yes.affected.sum().item(),
                        "feedback_changed": (yes.affected & ~matched).sum().item(),
                        "n": valid.sum(),
                        "inside": (valid & good).sum(),
                        "outside": (valid & false).sum(),
                        "correct_pair": (valid & good & ~false).sum(),
                    }
                )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        write(OUT / "boundary.csv", [r for group in pool.map(score, policies()) for r in group])
