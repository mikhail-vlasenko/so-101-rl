"""Verify the frozen baseline against the previous study and pool per seed."""

import csv
from collections import defaultdict

from mini_workbench.followup.bank import NAMES
from mini_workbench.followup.summary import read as previous
from mini_workbench.followup.summary import total
from mini_workbench.transfer.runs import write

from .text import OUT


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def verify(commands, chains):
    reference = {
        (r["run"], r["layout"], r["task"]): r
        for r in previous("commands")
        if r["run"].startswith("loaded-") and r["test"] == "clean"
    }
    handoff = {
        (r["run"], r["layout"]): r
        for r in previous("chaining")
        if r["run"].startswith("loaded-") and r["input"] == "text" and r["trigger"] == "gate"
    }
    for row in commands:
        if row["model"] == "actor" and row["mode"] == "fixed":
            key = row["run"], row["layout"], row["case"]
            old = reference.pop(key)
            for field in ("n", "win", "fire", "valid", "early", "lag"):
                if row[field] != old[field]:
                    raise ValueError(f"Controller drift for {key} on {field}")
    names = {
        "delivery": "delivered",
        "approved": "accepted",
        "confirmed": "clean_accepted",
    }
    for row in chains:
        if row["model"] == "actor" and row["mode"] == "fixed":
            key = row["run"], row["layout"]
            old = handoff.pop(key)
            for field in (
                "n",
                "held",
                "sent",
                "valid",
                "dropped",
                "delivery",
                "clean",
                "approved",
                "confirmed",
            ):
                if row[field] != old[names.get(field, field)]:
                    raise ValueError(f"Chain drift for {key} on {field}")
    if reference or handoff:
        raise ValueError("Missing baseline rows")


def summarize():
    commands, chains = read("commands"), read("chains")
    verify(commands, chains)
    groups = defaultdict(lambda: defaultdict(list))
    seeds = {r["run"]: r["seed"] for r in commands}
    for table, rows in (
        ("clean", commands),
        ("chain", chains),
        ("pair", read("pairs")),
        ("dev", read("thresholds")),
    ):
        for r in rows:
            groups[r["model"], r["mode"], seeds[r["run"]]][table].append(r)
    for (model, mode, seed), tables in sorted(groups.items()):
        clean = tables["clean"]
        if [len(tables[k]) for k in ("clean", "chain", "pair", "dev")] != [80, 8, 8, 4]:
            raise ValueError(f"Incomplete seed for {model}, {mode}, {seed}")
        out = {"model": model, "mode": mode, "seed": seed}
        for family, tasks in (
            ("all", NAMES[:10]),
            ("hold", NAMES[:2]),
            ("seen", NAMES[2:6]),
            ("omitted", NAMES[2:6]),
            ("touch", NAMES[6:8]),
            ("sequence", NAMES[8:10]),
        ):
            rows = [r for r in clean if r["case"] in tasks]
            if family in ("seen", "omitted"):
                rows = [r for r in rows if (r["case"] == r["omit"]) == (family == "omitted")]
            for field in ("n", "win", "fire", "valid", "early", "within4", "lag"):
                out[f"{family}_{field}"] = total(rows, field)
        for table in ("chain", "pair"):
            for field in tables[table][0]:
                if field not in ("run", "layout", "model", "mode", "seed", "omit"):
                    out[f"{table}_{field}"] = total(tables[table], field)
        out["abstain"] = sum(float(r["threshold"]) == 1 for r in tables["dev"])
        yield out


if __name__ == "__main__":
    write(OUT / "seeds.csv", list(summarize()))
