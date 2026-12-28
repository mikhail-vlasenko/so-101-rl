"""Pool omissions and layouts within seeds. Rebuild from CSVs only."""

import csv
from collections import defaultdict
from statistics import mean

from mini_workbench.followup.summary import read as previous
from mini_workbench.transfer.runs import write

from .data import NAMES, OUT
from .score import FIELDS, STRESS


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def baseline(motor, stress, slip):
    def key(r):
        return f"skip-{r['seed']}-{r['omit']}", r["layout"]

    commands = {
        (r["run"], r["layout"], r["test"], r["task"]): r
        for r in previous("commands")
        if r["run"].startswith("skip-")
    }
    controls = {
        (r["run"], r["layout"], r["test"]): r
        for r in previous("controls")
        if r["run"].startswith("skip-") and r["test"] in STRESS
    }
    drops = {
        (r["run"], r["layout"]): r
        for r in previous("deadlines")
        if r["run"].startswith("skip-") and r["phase"] == "halfway"
    }
    for row in motor:
        if row["name"] == "legacy" and row["subset"] in ("literal", "reserved"):
            case = "literal" if row["subset"] == "literal" else "clean"
            old = commands.pop((*key(row), case, row["task"]))
            if any(old[k] != row[k] for k in FIELDS):
                raise ValueError(f"Baseline command drift {row}")
    for row in stress:
        if row["name"] == "legacy":
            old = controls.pop((*key(row), row["condition"]))
            if any(old[k] != row[k] for k in FIELDS):
                raise ValueError(f"Baseline control drift {row}")
    for row in slip:
        if row["name"] == "legacy":
            old = drops.pop(key(row))
            if any(old[k] != row[k] for k in row if k in old):
                raise ValueError(f"Baseline drop drift {row}")
    if commands or controls or drops:
        raise ValueError("Missing historical comparisons")


def totals(rows, keys):
    return {k: sum(int(r[k]) for r in rows) for k in keys}


def motor_seeds():
    commands, stress, slip = read("motor"), read("stress"), read("slip")
    baseline(commands, stress, slip)
    groups = defaultdict(list)
    for r in commands:
        task = NAMES.index(r["task"])
        if task < 2:
            family = "hold"
        elif task < 6:
            family = "omitted" if task == int(r["omit"]) else "seen"
        elif task < 8:
            family = "touch"
        else:
            family = "sequence"
        groups[r["name"], r["seed"], r["subset"], family].append(r)
    for r in stress:
        groups[r["name"], r["seed"], r["condition"], "omitted"].append(r)
    for (name, seed, subset, family), rows in sorted(groups.items()):
        if len({(r["layout"], r["omit"]) for r in rows}) != 8:
            raise ValueError(f"Missing motor fold for {name} {seed} {family} {subset}")
        yield dict(name=name, seed=seed, subset=subset, family=family, **totals(rows, FIELDS))


def offline_seeds():
    groups = defaultdict(list)
    for r in read("offline"):
        groups[r["name"], r["seed"], r["subset"]].append(r)
    for (name, seed, subset), rows in sorted(groups.items()):
        if len({r["omit"] for r in rows}) != 4:
            raise ValueError(f"Missing offline fold for {name} {seed} {subset}")
        scores = {k: round(mean(float(r[k]) for r in rows), 6) for k in ("ece", "raw_ece", "nll")}
        yield dict(
            name=name,
            seed=seed,
            subset=subset,
            **totals(rows, ("n", "correct", "retrieved", "pairs", "both", "rank")),
            **scores,
        )


if __name__ == "__main__":
    write(OUT / "offline_seeds.csv", list(offline_seeds()))
    write(OUT / "motor_seeds.csv", list(motor_seeds()))
