"""Retrain matched omission policies with less information about the scene.

Run python -m research.transfer_contact after caching command and parser
features and fitting the pixel lookup. Only the landmark controls use the
lookup. Every fit starts from scratch. Time excludes all frozen evaluations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from mini_workbench.transfer.actor import Recipe, bank
from mini_workbench.transfer.archive import reduce_rows
from mini_workbench.transfer.audit import evaluate
from mini_workbench.transfer.checks import load, read
from mini_workbench.transfer.commands import COMMANDS, FINAL, OMISSIONS, ROOT
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.parse import OTHER_ITEMS, fit
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, counts, layout_seed, run, write
from research.transfer_review import FRESH

OUT = Path("research/transfer_contact")


def treatments(omit):
    # Fixed matches the previous integration treatment. Keep the role and
    # concatenation controls on both sides of the change in vision.
    fixed = Recipe(view="wrist", fusion="roles", omit=omit, disturb=True, auxiliary=True)
    landmarks = replace(fixed, width_grip=True)
    rgb = replace(landmarks, view="pixels", segment=True)
    return {
        "fixed": fixed,
        "landmarks": landmarks,
        "landmarks_late": replace(landmarks, fusion="late"),
        "rgb_late": replace(rgb, fusion="late"),
        "rgb": rgb,
        "rgb_clean": replace(rgb, disturb=False),
    }


def jobs():
    for seed in INTEGRATION_SEEDS:
        for omit in OMISSIONS:
            for name, cfg in treatments(omit).items():
                yield name, cfg, seed


def run_path(name, cfg, seed):
    return ROOT / "contact" / f"{name}-{COMMANDS[cfg.omit].name}-{seed}"


def train_one(job):
    name, cfg, seed = job
    return run((run_path(name, cfg, seed), cfg, seed))


def score(job):
    torch.set_num_threads(1)
    name, cfg, seed = job
    withheld = COMMANDS[cfg.omit].name
    path = run_path(name, cfg, seed)
    trained = read(path / "dev.csv")
    info = {"run": path.name, "treatment": name, "seed": seed, "withheld": withheld}
    fit_info = {**info, "seconds": trained[0]["seconds"], "joint": trained[0]["joint"]}
    model = load(path, cfg)
    parser = fit(cfg, seed, "bge", len(OTHER_ITEMS))
    rows, drops = [], []
    for layout in (layout_seed(seed), FRESH):
        case = {"run": path.name, "layout": layout}
        # Keep the reference commands and scoring fixed. The reader changes
        # only the fields supplied to the motor policy.
        exact = evaluate(model, layout, 128, stress="sustain")
        rows.extend({**case, "form": "exact", **row} for row in counts(exact))
        for form in FINAL:
            bge = evaluate(model, layout, 64, form, codes=parser, only=cfg.omit)
            rows.extend({**case, "form": form, **row} for row in counts(bge))
            for phase in ("original", "travel", "halfway"):
                clock = DropClock(64, phase)
                evaluate(model, layout, 64, form, "slip", codes=parser, only=cfg.omit, drops=clock)
                drops.append({**case, "form": form, "condition": phase, **clock.counts()})
    return fit_info, rows, drops


def controls(job):
    """Negative controls never change the environment's scored instruction."""
    torch.set_num_threads(1)
    name, cfg, seed = job
    path = run_path(name, cfg, seed)
    # Retest the fixed-contact policies under the harder rules too.
    model = load(path, replace(cfg, width_grip=True))
    fields = bank(cfg)
    rows = []
    for test in ("clean", "dark", "tray", "miss", "offset", "both_lag", "wrong_item", "wrong_side"):
        code, stress = fields, test
        if test in ("wrong_item", "wrong_side"):
            field = slice(3, 5) if test == "wrong_item" else slice(5, 7)
            code = fields.clone()
            code[..., field] = fields[..., field].flip(-1)
            stress = "clean"
        env = evaluate(model, FRESH, 64, stress=stress, codes=code, only=cfg.omit)
        rows.append(
            {
                "run": path.name,
                "test": test,
                "affected": int(env.intervened.sum()),
                **reduce_rows(counts(env)),
            }
        )
    return rows


def report(workers):
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(score, jobs()))
        probes = [row for group in pool.map(controls, jobs()) for row in group]
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "runs.csv", [run_info for run_info, _, _ in results])
    write(OUT / "commands.csv", [r for _, rows, _ in results for r in rows])
    write(OUT / "deadlines.csv", [r for _, _, drops in results for r in drops])
    write(OUT / "controls.csv", probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(train_one, jobs()):
            print(result, flush=True)
    report(args.workers)


if __name__ == "__main__":
    main()
