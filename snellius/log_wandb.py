"""Log Snellius runs independently of the GPU trainer.

Use the existing W&B Python environment. Read complete JSON lines as the
trainer flushes them. Pass a job directory alone to backfill a finished run.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import yaml

from src.metrics.schema import GROUPS, KEYS, Milestones, evaluation_metrics, run_config, training_metrics


def history(path, done):
    """Leave a partial final write for the next poll."""
    with path.open() as stream:
        while True:
            finished = done is None or done.exists()
            pos = stream.tell()
            line = stream.readline()
            if line.endswith("\n"):
                yield json.loads(line)
            elif finished:
                if line:
                    raise ValueError(f"Incomplete final record in {path}")
                return
            else:
                stream.seek(pos)
                time.sleep(2)


def evaluation(folder, task):
    """Select a single final checkpoint and seed for the entire evaluation matrix."""
    replay = folder/"eval_unassisted/metrics.json"
    if task == "lift" and replay.is_file():
        data = json.loads(replay.read_text())
        result = evaluation_metrics(data)
        for key in ("empty", "retry", "recovered", "solver_limit"):
            result["eval_lift/"+key] = data["mean"][key]/data["worlds"]
        for mode in ("reference_mean", "reference_nominal"):
            if mode not in data:
                continue
            for key in ("ten", "short", "empty", "retry", "recovered", "table", "solver_limit"):
                metric = {"ten": "success", "table": "floor_before_success"}.get(key, key)
                result[f"eval_{mode}/{metric}"] = data[mode][key]/data["worlds"]
        return result

    pattern = {"sponge_machine": "eval_machine_final_*/metrics.json",
               "sort": "eval_sort_final_*/metrics.json"}.get(task, "eval*_lift_policy*/metrics.json")
    paths = sorted(folder.glob(pattern), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for path in paths:
        data = json.loads(path.read_text())
        if data["checkpoint"] != "final.pt":
            continue
        result = evaluation_metrics(data)
        # Video diagnostics may cover a longer horizon than the training budget.
        for key, value in data["history"][-1].items():
            if key in ("seconds", "checkpoint", "short", "by_deadline"):
                continue
            prefix = "eval" if key == "stage" else f"eval_{task}"
            result[f"{prefix}/{key}"] = value
        return result
    return {}


def publish(folder, done, revision, *, local=False):
    path = folder/"train.jsonl"
    while not path.exists():
        if done is None or done.exists():
            raise FileNotFoundError(path)
        time.sleep(2)
    cfg = yaml.safe_load((folder/"config.yaml").read_text())
    settings = yaml.safe_load((Path(__file__).resolve().parents[1]/"conf/config.yaml").read_text())["wandb"]
    if not settings["enabled"] or (cfg["updates"] is not None and cfg["updates"] <= 2):
        return
    import wandb

    job = "local" if local else folder.name.removeprefix("snellius-")
    if not local and not job.isdecimal():
        raise ValueError("Expected a snellius-JOBID output folder")
    cfg = run_config(cfg)
    task = cfg["task"]
    tags = ["local" if local else "snellius", "wrist", task, cfg["memory"], cfg["experiment"],
            cfg["action_spread"], cfg["origin"]]
    if revision is None:
        revision = (folder/"commit.txt").read_text().strip()
    if local:
        run_id = "wrist-local-"+folder.name
    else:
        cfg["slurm_job"] = job
        run_id = "wrist-snellius-"+job
    url_file = folder/"wandb-url.txt"
    # Leave the existing display name alone on resume.
    name = None if url_file.exists() else cfg.get("run_name") or cfg["experiment"]
    cfg["revision"] = revision
    milestones = Milestones(cfg)
    run = wandb.init(entity=settings["entity"], project=settings["project"], name=name,
                     id=run_id, resume="allow", mode="online", dir=str(folder),
                     config=cfg, tags=tags, save_code=False,
                     settings=wandb.Settings(console="off", disable_git=True, init_timeout=35))
    try:
        print("W&B", run.url, flush=True)
        url_file.write_text(run.url+"\n")
        # Backfills can upload an entire training session in a few seconds.
        axis = KEYS["seconds"]
        run.define_metric(axis)
        for group in (*GROUPS, task):
            run.define_metric(group+"/*", step_metric=axis)
        first = run.step
        for row in history(path, done):
            milestones.observe(row)
            if row["iteration"] >= first:
                run.log(training_metrics(row, task), step=row["iteration"])
        if done is not None and int(done.read_text()) != 0:
            raise RuntimeError(f"Slurm training or evaluation failed for {job}")
        run.summary.update({**milestones.summary, **evaluation(folder, task)})
    finally:
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--done", type=Path, help="Watch until Slurm writes its exit status")
    parser.add_argument("--revision")
    parser.add_argument("--local", action="store_true", help="use a unique local run folder as the ID")
    args = parser.parse_args()
    if os.environ.get("WANDB_MODE") != "disabled":
        publish(args.folder.resolve(), args.done, args.revision, local=args.local)
