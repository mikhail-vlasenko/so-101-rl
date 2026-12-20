"""When did PPO first sample a retrieval, and when did it become common?

Each JSONL row summarizes one batch collected before a PPO update. The
timestamp and cumulative step count include that entire batch. They give an
upper bound on the time of its first success, never an episode's exact time.
Only full trailing windows contribute to learning thresholds.
"""
import csv
import json
from collections import defaultdict

# The study fixed the training batch at 256 parallel single-episode worlds.
WORLDS = 256
WINDOW = 5
DESKTOP = ("none-splitPriv-31951", "episodic-splitPriv-31951")


def summarize(key, source, batches):
    """Report batch-end time and samples. Missing crossings stay blank in CSV."""
    result = dict(setting=key, source=source, batches=len(batches), episodes_per_batch=WORLDS)
    curve = []
    first = None
    rates = []
    hits = []
    for i, row in enumerate(batches):
        count = WORLDS*row["success"]
        if (row["iteration"] != i+1 or row["skipped_batches"] != 0
                or not 0 <= count <= WORLDS or count != int(count)
                or row["seconds"] <= (batches[i-1]["seconds"] if i else 0)
                or row["steps"] <= (batches[i-1]["steps"] if i else 0)):
            raise ValueError(f"Check rollout order, skipped batches or success fraction in {key}, row {i+1}")
        if count and first is None:
            first = row
        hits.append(int(count))
        if len(hits) >= WINDOW:
            wins = sum(hits[-WINDOW:])
            curve.append([round(row["seconds"], 2), wins])
            rates.append((row, wins/(WORLDS*WINDOW)))
    if not rates:
        raise ValueError(f"Need {WINDOW} completed batches for {key}")
    result.update(first_batch=first["iteration"] if first else None,
                  first_batch_end_s=round(first["seconds"], 2) if first else None,
                  first_batch_end_steps=first["steps"] if first else None,
                  wins_batch_1=hits[0], wins_first_10_batches=sum(hits[:10]),
                  wins_total=sum(hits), last_batch_end_s=round(batches[-1]["seconds"], 2))
    for target in (1, 10, 50, 90):
        crossing = next((r for r, rate in rates if rate >= target/100), None)
        result[f"t{target}_s"] = round(crossing["seconds"], 2) if crossing else None
        result[f"t{target}_steps"] = crossing["steps"] if crossing else None
    result.update(peak_window_pct=round(100*max(v for _, v in rates), 3),
                  last_window_pct=round(100*rates[-1][1], 3))
    return result, curve


def training_history(study, jobs):
    # snellius-batches.csv is a projection of train.jsonl fields, checked
    # against the first and last log records and the final evaluation time.
    rows = defaultdict(list)
    with (study/"snellius-batches.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            rows[record.pop("job")].append({k: float(v) if k in ("seconds", "success", "grasp", "drawer_open")
                                            else int(v) for k, v in record.items()})
    completed = {k: j for k, j in jobs.items() if j["state"] == "COMPLETED"}
    if set(rows) != {j["id"] for j in completed.values()}:
        raise ValueError("Training histories must cover exactly the completed Snellius policies")

    summaries, curves = [], {}
    for key, job in completed.items():
        history = rows[job["id"]]
        if abs(history[-1]["seconds"]-job["eval"]["s"]) > .01:
            raise ValueError(f"Final training and evaluation times disagree for {key}")
        summary, curves[key] = summarize(key, job["id"], history)
        summaries.append(summary)
    for key in DESKTOP:
        name, seed = key.rsplit("-", 1)
        folder = study.parent/"policies"/f"vision-{name}-s{seed}"
        history = [json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()]
        summary, curves[folder.name] = summarize(folder.name, "desktop", history)
        summaries.append(summary)

    with (study/"discovery.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return dict(batch=WORLDS, window=WINDOW, curves=curves, summaries=summaries)
