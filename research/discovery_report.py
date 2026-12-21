"""Read-only, compact summaries from the cluster login checkout or local runs.

The normal unit is one 256-world PPO update. Count post-fork wins starting
with the first *fresh* batch. Always retain misses in threshold summaries.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys


def history(folder):
    rows = list(map(json.loads, (folder/"train.jsonl").read_text().splitlines()))
    if not rows or any(r["iteration"] != i or r.get("skipped_batches", 0) for i, r in enumerate(rows, 1)):
        raise ValueError(f"Check rollout order and overflows for {folder}")
    return rows


def count(rows, key):
    return round(sum(r[key] for r in rows)*256)


def threshold(rows, rate):
    for i in range(9, len(rows)):
        if mean(r["success"] for r in rows[i-9:i+1]) >= rate:
            return rows[i]["steps"]
    return None


def training(folder):
    rows = history(folder)
    final = rows[-1]
    result = dict(updates=len(rows), steps=final["steps"], seconds=round(final["seconds"], 2),
                  first=count(rows[:1], "success"), wins10=count(rows[:10], "success"),
                  wins50=count(rows[:50], "success"), open10=count(rows[:10], "drawer_open"),
                  open40=count(rows[30:40], "drawer_open"), step10=threshold(rows, .1),
                  step90=threshold(rows, .9), end10=count(rows[-10:], "success"))
    paths = list(folder.glob("eval_drawer_final_*/metrics.json"))
    if paths:
        metrics = json.loads(next(p for p in paths if "_7849_" in p.parent.name).read_text())
        if metrics["worlds"] != 256:
            raise ValueError("This report assumes 256 starts")
        last = metrics["history"][-1]
        scores = metrics["conditions"]["dr_on"]
        result.update(opened=round(last["drawer_open"]*256), wins=metrics["successes"],
                      sampled=round(scores["sample"]["success"]*256), held=round(last["final"]*256),
                      flags=round(last["solver_limit"]*256), table=round(scores["mean"]["table_rate"]*256))
    return result


def free(folder):
    rows = history(folder)
    return dict(n=len(rows), opened=count(rows, "drawer_open"), seen=count(rows, "seen"),
                grasp=count(rows, "grasp"), wins=count(rows, "success"), cells=round(mean(r["cells"] for r in rows)),
                open_end=count(rows[-10:], "drawer_open"), seen_end=count(rows[-10:], "seen"),
                grasp_end=count(rows[-10:], "grasp"), wins_end=count(rows[-10:], "success"),
                cells_end=round(mean(r["cells"] for r in rows[-10:])), table=count(rows, "table_rate"))


def branches(folder):
    first = json.loads((folder/"first.json").read_text())
    starts = set()
    for mode in first.get("modes", ("plain", "slow", "actor", "critic")):
        rows = history(folder/mode)
        result = json.loads((folder/mode/"audit.json").read_text())
        starts.add(result["starts"])
        if (result["batch"] != first["batch"] or count(rows[:1], "success") != first["wins"]
                or len(rows) != first["fresh_updates"]+1 or len(starts) != 1):
            raise ValueError(f"Check shared batch or starts for {folder}")
        fresh = rows[1:]
        yield dict(mode=mode, seed=result["seed"], attempts=first["attempts"], first=first["wins"],
                   adv2=round(rows[0]["advantage_before_30"], 3) if "advantage_before_30" in rows[0] else None,
                   adv4=round(rows[0]["advantage_before_60"], 3) if "advantage_before_60" in rows[0] else None,
                   fresh=len(fresh), steps=rows[-1]["steps"]-rows[0]["steps"],
                   new10=count(fresh[:10], "success"), new=count(fresh, "success"),
                   opened=count(fresh, "drawer_open"), end10=count(fresh[-10:], "success"),
                   end_open=count(fresh[-10:], "drawer_open"), audit_open=result["opened"],
                   wins=result["wins"], held=result["at_end"], table=result["table"])


def report(root, jobs, mode):
    for job in jobs:
        path = root/"policies"/f"snellius-{job}" if job.isnumeric() else root/job
        if mode == "transfer":
            for p in sorted(path.glob("*.json")):
                data = json.loads(p.read_text())
                yield dict(job=job, source=data["source"], n=data["worlds"], lift=data["lift"],
                           kl=round(data["kl"], 5), opened=data["opened"], wins=data["wins"],
                           held=data["at_end"], flags=data["solver_limit"], table=data["table"])
        elif mode == "rare":
            for row in branches(path):
                yield dict(job=job, **row)
        elif mode == "free":
            yield dict(job=job, **free(root/"discovery"/job if job.isnumeric() else path))
        else:
            yield dict(job=job, **training(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("mode", choices=["train", "free", "rare", "transfer"])
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    records = list(report(args.root, args.jobs, args.mode))
    writer = csv.DictWriter(sys.stdout, fieldnames=dict.fromkeys(k for row in records for k in row))
    writer.writeheader()
    writer.writerows(records)
