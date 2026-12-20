"""Rebuild the local 20 December drawer report with python -m research.drawer_report.

The template lives in Git. Its evidence and replay stay beside the generated
index in outputs/drawer-study. No server, network or GPU is needed.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/drawer-study"
SEEDS = (31951, 49201, 76853)
MEASURES = ("opened", "pinch", "wins", "two_s", "at_end", "ten")


def comparisons(jobs, logged):
    """Match policies by training job, never by order in a Slurm log."""
    reference = jobs["wideCurve"]["audit"][0]["starts"]
    policies = {}

    def add(audit, key, seed):
        job = jobs[key]
        if f"lift.seed={seed}" not in job["cmd"].split():
            raise ValueError(f"Unexpected seed for {key}")
        identifier = job["id"]
        records = [r for r in jobs[audit]["audit"] if r["folder"] == f"snellius-{identifier}"]
        records.sort(key=lambda r: r["seconds"])
        budgets = [0, 15, 30] if audit.startswith("adapt") else [0, 5, 10, 15, 30]
        if len(records) != len(budgets) or any(
            not 0 <= t*60-r["seconds"] < 60 for t, r in zip(budgets, records)
        ):
            raise ValueError(f"Unexpected checkpoint times for {key}")
        for r in records:
            if (r["starts"], r["seed"], r["worlds"], r["iterations"], r["ls_iterations"]) != (
                    reference, 638687, 1024, 10, 20):
                raise ValueError(f"Unmatched evaluation for {key}")
        policies[key] = dict(id=identifier, logged=identifier in logged, history=[
            {k: r[k] for k in ("checkpoint", "seconds", *MEASURES)} for r in records])

    def group(audit, keys):
        for seed, key in zip(SEEDS, keys, strict=True):
            add(audit, key, seed)
        return keys

    plain = group("plainCurve", ["warm", "warm2", "warm3"])
    groups = {"global": {"None": plain}, "adaptive": {}, "noise": {}}
    for label, method, prefix in [
        ("Ensemble", "ensemble", "wideensemble"),
        ("Dirichlet", "dirichlet", "widedirichlet"),
        ("Fixed milestones", "fixed", "widefixed"),
        ("Decaying milestones", "wide", "countWide"),
        ("Shuffled Dirichlet", "shuffle", "wideshuffle"),
    ]:
        groups["global"][label] = group(method+"Curve", [prefix+str(s) for s in SEEDS])
    for label, prefix in [("None", "slow"), ("Ensemble", "dyn"), ("Dirichlet", "post"),
                          ("Fixed milestones", "fixed"), ("Decaying milestones", "count")]:
        keys = []
        for seed in SEEDS:
            suffix = "" if seed == 49201 and prefix in ("slow", "dyn", "count") else str(seed)
            key = prefix+suffix
            add(f"adaptAudit{seed}", key, seed)
            keys.append(key)
        groups["adaptive"][label] = keys
    for label, prefix in [("Reset σ = 0.16", "reset16_"), ("Reset σ = 0.32", "reset32_"),
                          ("Imported σ", "width1"), ("Imported ×1.7", ""),
                          ("×1.7 independent", "independent")]:
        groups["noise"][label] = group(prefix+"Curve", [prefix+str(s) for s in SEEDS]) if prefix else plain
    return dict(policies=policies, groups=groups)


def lift_probe():
    log = ROOT / "outputs/policies/lift-global32-drive-s31951/train.jsonl"
    updates = [json.loads(line) for line in log.read_text().splitlines()]
    samples = []
    for line in (STUDY / "local-parents.log").read_text().splitlines():
        if line.startswith("PARENT "):
            row = json.loads(line.removeprefix("PARENT "))
            step = len(updates) if row["name"] == "final.pt" else int(row["name"][4:-3])
            row["seconds"] = round(updates[step-1]["seconds"])
            samples.append(row)
    if not samples or samples[-1]["name"] != "final.pt":
        raise ValueError("Missing final transfer probe")
    return samples


def main():
    jobs = json.loads((STUDY / "runs.json").read_text())
    with (STUDY / "jobs.csv").open(newline="") as stream:
        logged = {row["Slurm job"] for row in csv.DictReader(stream) if row["WandB"]}
    report = comparisons(jobs, logged)
    report["probe"] = lift_probe()
    report["seeds"] = SEEDS
    pilots = ("base", "global", "narrowH", "whiteH", "coldfixed31951", "coldcounts31951",
              "coldensemble31951", "colddirichlet31951", "warmB", "slow", "noTable49201",
              "dyn", "shuf49201", "post49201", "fixed49201", "count")
    report["pilots"] = {}
    for key in pilots:
        job = jobs[key]
        result = job["eval"]
        if (result["seed"], result["n"]) != (7849, 256):
            raise ValueError(f"Unmatched pilot evaluation for {key}")
        report["pilots"][key] = dict(id=job["id"], logged=job["id"] in logged,
                                     opened=result["drawer_open"], pinch=result["pinch"],
                                     wins=result["success"])
    template = Path(__file__).with_suffix(".html").read_text()
    content = json.dumps(report, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    (STUDY / "index.html").write_text(template.replace("/*REPORT_DATA*/", content))


if __name__ == "__main__":
    main()
