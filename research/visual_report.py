"""Rebuild the offline curiosity explainer from a saved experiment snapshot.

Run python -m research.visual_report from the study worktree. The snapshot
records the time of the queue check and local training status. The job CSV
supplies the verified W&B URLs.
Never use the build time as a proxy for the last Slurm query.
"""
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1] / "outputs/curiosity-study"


def evidence():
    data = json.loads((STUDY / "snapshot.json").read_text())
    jobs = json.loads((STUDY / "runs.json").read_text())
    with (STUDY / "jobs.csv").open(newline="") as stream:
        links = {row["Slurm job"]: row["WandB"] for row in csv.DictReader(stream)}
    if len(links) != len(jobs) or set(links) != {j["id"] for j in jobs.values()}:
        raise ValueError("Job manifest and Slurm snapshot disagree")
    spent = reserved = 0
    data["jobs"] = {}
    for key, job in jobs.items():
        cmd = job["cmd"].split()
        status = job["state"]
        if "--drawer-solver" in cmd:
            if status == "COMPLETED":
                spent += job["elapsed"]
            elif status in ("PENDING", "RUNNING"):
                reserved += job["minutes"]*60
            else:
                raise ValueError(f"Inspect evaluation job {key} with state {status}")
            audit = dict(id=job["id"], state=status)
            if status == "COMPLETED":
                audit["audit"] = job["audit"]
            data.setdefault("audits", []).append(audit)
            continue
        row = dict(id=job["id"], state=status, url=links[job["id"]],
                   gpu=cmd[cmd.index("-p")+1].removeprefix("gpu_").upper(),
                   rev=cmd[cmd.index(".worktrees/visual-curiosity/snellius/train.sbatch")+1][:7],
                   duration=int(next(arg.split("=")[1] for arg in cmd if arg.startswith("lift.seconds=")))//60)
        if status == "COMPLETED":
            result = job["eval"]
            if (result["seed"], result["n"]) != (7849, 256):
                raise ValueError(f"Unmatched Snellius replay for {key}")
            spent += job["elapsed"]
            row.update(eval=result, elapsed=job["elapsed"])
        elif status in ("PENDING", "RUNNING"):
            reserved += job["minutes"]*60
            row["reason"] = job["reason"]
            if status == "RUNNING":
                elapsed = 0
                for field in job["time"].split(":"):
                    elapsed = elapsed*60 + int(field)
                minutes = row["duration"]+1
                checked = datetime.strptime(data["asOf"], "%d %b %Y · %H:%M CET")
                eta = checked + timedelta(minutes=max(1, minutes-elapsed//60))
                row.update(eta=eta.strftime("%H:%M"), progress=min(100, elapsed*100/(60*minutes)))
        else:
            raise ValueError(f"Inspect {key} before publishing its status {status}")
        data["jobs"][key] = row
    data.update(spent=f"{spent/3600:.2f}", reserved=f"{reserved/3600:.2f}")
    local = []
    blind = []
    fingerprints = set()
    blind_starts = set()
    retained = []
    for path in STUDY.glob("*/vision-*.json"):
        trial = json.loads(path.read_text())
        if trial["folder"] == "vision-retain-s76853" and trial["checkpoint"] == "final.pt":
            if (trial["worlds"], trial["iterations"], trial["ls_iterations"]) != (1024, 40, 80):
                raise ValueError(f"Unexpected retention settings in {path}")
            retained.append({k: trial[k] for k in ("seed", "wins", "two_s", "at_end",
                                                   "table", "solver_limit", "median_s")})
        if trial["seed"] == 182683:
            blind_starts.add((trial["worlds"], trial["iterations"], trial["ls_iterations"], trial["starts"]))
            blind.append({k: trial[k] for k in ("folder", "seconds", "opened", "wins", "median_s",
                                                 "two_s", "at_end", "table", "solver_limit")})
            continue
        if trial["seed"] != 934771:
            continue
        fingerprints.add((trial["worlds"], trial["iterations"], trial["ls_iterations"], trial["starts"]))
        local.append({k: trial[k] for k in ("folder", "seconds", "opened", "pinch", "wins",
                                             "at_end", "table", "solver_limit", "worlds", "seed")})
    if len(fingerprints) != 1 or next(iter(fingerprints))[:3] != (512, 40, 80):
        raise ValueError("Expected matched, higher-precision desktop replays")
    if len(blind_starts) != 1 or next(iter(blind_starts))[:3] != (1024, 40, 80):
        raise ValueError("Expected matched fresh desktop replays")
    if sorted(r["seed"] for r in retained) != [182683, 490711, 846271]:
        raise ValueError("Check the three retention replays")
    data["retained"] = sorted(retained, key=lambda x: x["seed"])
    data["blind"] = sorted(blind, key=lambda x: (x["folder"], x["seconds"]))
    data["local"] = sorted(local, key=lambda x: (x["folder"], x["seconds"]))
    return data


def main():
    template = Path(__file__).with_suffix(".html").read_text()
    content = json.dumps(evidence(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (STUDY / "index.html").write_text(template.replace("SNAPSHOT_DATA", content.replace("<", r"\u003c")))


if __name__ == "__main__":
    main()
