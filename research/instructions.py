"""Audit direct-instruction results on disk, without the GPU environment.

From a checkout with the job results, run python3 -m research.instructions JOB ...
or pass local run directories. Counts cover all starts, including timeouts.
Use --progress for incomplete runs.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import yaml


def read(folder, progress):
    cfg = yaml.safe_load((folder/"config.yaml").read_text())
    c = cfg["sort"]
    rows = (folder/"train.jsonl").read_text().splitlines(keepends=True)
    records = [json.loads(row) for row in rows if row.endswith("\n")]
    record = records[-1]
    result = dict(run=folder.name.removeprefix("snellius-"), study=c["study"],
                  variant=cfg["run_name"], seed=cfg["seed"], device=cfg["hardware"].replace("NVIDIA ", ""),
                  updates=record["iteration"], seconds=round(record["seconds"]), steps=record["steps"],
                  skipped=record["skipped_batches"])
    if progress:
        tail = records[-10:]
        for key in ("success", "pickup", "hold_success", "left_success", "right_success",
                    "wrong_object", "wrong_tray", "solver_limit"):
            if key in record:
                result[key] = round(sum(row[key] for row in tail)/len(tail), 3)
        return result

    seed = cfg["eval_seed"]
    m = json.loads((folder/f"eval_sort_final_{seed}"/"metrics.json").read_text())
    n, total = m["starts"], m["worlds"]
    if m["seed"] != seed or m["checkpoint"] != "final.pt" or m["conditions"].keys() != {"dr_off"}:
        raise ValueError(f"{folder}: unexpected evaluation")
    mean, sampled = (m["conditions"]["dr_off"][k] for k in ("mean", "sample"))
    score = m["history"][-1]
    success = round(mean["success"]*total)
    timeout = round(mean["timeout"]*total)
    failed = round(mean["terminal_failure"]*total)
    if success+timeout+failed != total or success != score["successes"]:
        raise ValueError(f"{folder}: episode outcomes do not partition starts")
    result.update(eval_seed=seed, starts=n, wins=success, trials=total, all_goals=round(score["all_goals"]*n))
    subjects = ["sponge"] if c["study"] == "direction" else ["sponge", "brick"]
    verbs = ["hold", "left"] if c["study"] == "selection" else ["hold", "left", "right"]
    labels = [s+"_"+v for s in subjects for v in verbs]
    placements = len(labels) - len(subjects)
    if c["study"] == "interactions":
        labels.extend(("drawer_open", "drawer_close", "switch_high", "switch_low"))
    if total != n*len(labels):
        raise ValueError(f"{folder}: unexpected number of trials")
    for name in labels:
        key = name.removeprefix("sponge_") if c["study"] == "direction" else name
        result[name] = round(score[key+"_success"]*n)
        if key+"_touch" in score:
            result[name+"_touch"] = round(score[key+"_touch"]*n)
    if sum(result[k] for k in labels) != success:
        raise ValueError(f"{folder}: incorrect goal total")
    result["all_placements"] = round(score["all_placements" if "all_placements" in score else "both_trays"]*n)
    wrong = round(score["wrong_tray"]*n*placements)
    other = round(score["wrong_object"]*total) if len(subjects)>1 else 0
    if wrong+other != failed:
        raise ValueError(f"{folder}: incomplete failure attribution")
    result.update(wrong_tray=wrong, wrong_object=other, timeout=timeout,
                  sample_wins=round(sampled["success"]*total), sample_all=round(score["sample_all_goals"]*n),
                  solver_limits=round(score["solver_limit"]*total))
    if c["study"] == "composition":
        holdout = c["holdout"]
        if holdout in cfg["goal_history"] or holdout != score["held_out_goal"]:
            raise ValueError(f"{folder}: invalid held-out split")
        result.update(holdout=holdout, sample_held_out=round(score["sample_held_out_success"]*n))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    folders = [Path("outputs/policies")/("snellius-"+run) if run.isdecimal() else Path(run)
               for run in args.runs]
    rows = [read(folder, args.progress) for folder in folders]
    writer = csv.DictWriter(sys.stdout, fieldnames=dict.fromkeys(k for row in rows for k in row),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
