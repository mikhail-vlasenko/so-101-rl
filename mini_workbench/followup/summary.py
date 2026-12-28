"""Aggregate the two historical layout banks by independent training seed.

Run from the committed CSVs without checkpoints. Pool omission counts before
taking rates. The calibration error uses ten equal-width probability bins.
"""

import csv
from collections import defaultdict

from mini_workbench.transfer.runs import write

from .bank import NAMES, OUT


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def summarize():
    runs = {r["run"]: r for r in read("runs")}
    groups = defaultdict(lambda: defaultdict(list))
    for table in ("commands", "controls", "calibration", "deadlines", "chaining"):
        for row in read(table):
            meta = runs[row["run"]]
            group = (meta["name"], row["input"], meta["seed"])
            row["omit"] = meta["omit"]
            groups[group][table].append(row)
    for (name, mode, seed), tables in sorted(groups.items()):
        clean = [r for r in tables["commands"] if r["test"] == "clean"]
        omitted = [r for r in clean if r["task"] == r["omit"]]
        matched = {(r["layout"], r["omit"]) for r in omitted}
        if len(matched) != 8 or len(omitted) != 8 or len(clean) != 80:
            raise ValueError(f"Incomplete omission block for {name}, {mode}, {seed}")
        summary = {"name": name, "input": mode, "seed": seed}
        for label, tasks in (
            ("hold", NAMES[:2]),
            ("seen", NAMES[2:6]),
            ("touch", NAMES[6:8]),
            ("sequence", NAMES[8:10]),
        ):
            subset = [r for r in clean if r["task"] in tasks and r["task"] != r["omit"]]
            summary[label] = total(subset, "win")
        summary["omitted"] = total(omitted, "win")
        summary["wrong"] = total(omitted, "wrong")
        for stress in ("dark", "blank", "table_patch", "decoy", "brick_patch", "miss", "tray"):
            summary[stress] = total([r for r in tables["controls"] if r["test"] == stress], "win")
        drops = [r for r in tables["deadlines"] if r["phase"] == "halfway"]
        for field in ("affected", "after40", "win40"):
            summary[field] = total(drops, field)
        for field in ("win", "lost", "regrasp", "fire", "valid", "early", "neg", "fp", "pos", "tp"):
            summary[field] = total(clean, field)
        observations = summary["neg"] + summary["pos"]
        if observations != total(tables["calibration"], "n") or summary["pos"] != total(
            tables["calibration"], "positive"
        ):
            raise ValueError("Completion and calibration populations differ")
        summary["brier"] = round(sum(float(r["squared"]) for r in clean) / observations, 7)
        difference = defaultdict(float)
        for row in tables["calibration"]:
            difference[row["bin"]] += float(row["sum_p"]) - int(row["positive"])
        summary["ece"] = round(sum(map(abs, difference.values())) / observations, 7)
        for trigger in ("gate", "carry_memory", "oracle"):
            rows = [r for r in tables["chaining"] if r["trigger"] == trigger]
            for field in ("valid", "dropped", "delivered", "clean", "clean_accepted"):
                summary[f"{trigger}_{field}"] = total(rows, field)
        yield summary


if __name__ == "__main__":
    write(OUT / "seeds.csv", list(summarize()))
