"""Cross unseen instructions with sensor and physical disturbances."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import torch

from .audit import DELAYS, evaluate
from .checks import load
from .commands import FINAL, ROOT
from .parse import OTHER_ITEMS, fit
from .runs import jobs, layout_seed, write

CONDITIONS = ("clean", "offset", "blank", "delay", "tray", "slip")


def run(job, conditions=CONDITIONS):
    path, cfg, seed = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    codes = fit(cfg, seed, "bge", len(OTHER_ITEMS))
    rows = []
    for scenario in conditions:
        exact = evaluate(net, layout_seed(seed), 64, only=cfg.omit, stress=scenario)
        for form in FINAL:
            test = evaluate(
                net, layout_seed(seed), 64, form=form, only=cfg.omit, codes=codes, stress=scenario
            )
            rows.append(
                {
                    "run": path.name,
                    "form": form,
                    "scenario": scenario,
                    "n": test.n,
                    "oracle": int(exact.win.sum()),
                    "win": int(test.win.sum()),
                    "lost": int((exact.win & ~test.win).sum()),
                    "gained": int((~exact.win & test.win).sum()),
                    "affected": int(test.intervened.sum()),
                    "recovered": int((test.win & test.intervened).sum()),
                    "grasp": int(test.grasp.sum()),
                    "halfway": int(test.halfway.sum()),
                    "wrong": int(test.wrong.sum()),
                }
            )
    return rows


def timing(job):
    return run(job, ("clean", "slip", *DELAYS, "inertia"))


def direct(job):
    """Use the same omission, wording and physical starts as the separate reader."""
    path, cfg, seed = job
    torch.set_num_threads(1)
    model = load(path, cfg)
    rows = []
    for form in (0, *FINAL):
        env = evaluate(model, layout_seed(seed), 64, form=form, stress="sustain")
        for task, group in (
            ("hold", ~env.place),
            ("familiar", env.place & (env.ids != cfg.omit)),
            ("withheld", env.ids == cfg.omit),
        ):
            rows.append(
                {
                    "run": path.name,
                    "form": form,
                    "task": task,
                    "n": int(group.sum()),
                    "win": int(env.win[group].sum()),
                    "wrong": int(env.wrong[group].sum()),
                    "grasp": int(env.grasp[group].sum()),
                    "halfway": int(env.halfway[group].sum()),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--integration", action="store_true")
    group.add_argument("--direct", action="store_true")
    group.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    block = "integration" if args.integration else "confirm"
    file = "integration.csv" if args.integration else "joint.csv"
    tasks = [j for j in jobs(block) if j[1].fusion == "roles" and j[1].omit >= 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.timing:
            matched = [j for b in ("integration", "timing") for j in jobs(b) if j[1].auxiliary]
            write(ROOT / "timing.csv", [r for rows in pool.map(timing, matched) for r in rows])
        elif args.direct:
            readers = [
                j
                for b in ("confirm", "optics")
                for j in jobs(b)
                if j[1].language != "bits" and j[1].omit >= 0
            ]
            write(ROOT / "direct.csv", [r for rows in pool.map(direct, readers) for r in rows])
        else:
            write(ROOT / file, [r for rows in pool.map(run, tasks) for r in rows])
