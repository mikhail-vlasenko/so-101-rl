"""Replay frozen integration actors with paired changes to drop timing and feedback.

Run python -m research.transfer_review after the integration study. Uses local
checkpoints and cached BGE features. The original rollout and scorer run intact
in each worker, with a longer horizon and instrumentation around Desk.step.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.transfer import audit
from mini_workbench.transfer.archive import OUT
from mini_workbench.transfer.checks import load, read
from mini_workbench.transfer.commands import FINAL
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.parse import OTHER_ITEMS, fit
from mini_workbench.transfer.runs import jobs, layout_seed, write

FRESH = 37609


def replay(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    actor = load(path, cfg)
    reader = fit(cfg, seed, "bge", len(OTHER_ITEMS))

    rows = []
    for layout in (layout_seed(seed), FRESH):
        for condition in ("original", "sensor", "travel", "halfway"):
            for form in FINAL:
                clock = DropClock(64, condition)
                audit.evaluate(
                    actor,
                    layout,
                    64,
                    form=form,
                    only=cfg.omit,
                    codes=reader,
                    stress="slip",
                    drops=clock,
                )
                rows.append(
                    {
                        "run": path.name,
                        "seed": seed,
                        "layout": layout,
                        "form": form,
                        "condition": condition,
                        **clock.counts(),
                    }
                )
    return rows


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = [row for batch in pool.map(replay, jobs("integration")) for row in batch]
    expected = {
        (r["run"], int(r["form"])): (int(r["win"]), int(r["affected"]))
        for r in read(OUT / "joint.csv")
        if r["scenario"] == "slip" and r["run"].startswith("integration-")
    }
    observed = {
        (r["run"], r["form"]): (r["win40"], r["affected"])
        for r in rows
        if r["condition"] == "original" and r["layout"] == layout_seed(r["seed"])
    }
    if len(expected) != 120 or observed != expected or len(rows) != 8 * len(expected):
        raise ValueError("Frozen drop controls disagree with the integration archive")
    write(OUT / "deadlines.csv", rows)


if __name__ == "__main__":
    main()
