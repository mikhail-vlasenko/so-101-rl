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

from src.policy.settings import policy_settings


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


def task_name(cfg):
    if "machine" in cfg and cfg["machine"]["enabled"]:
        return "sponge_machine"
    if "drawer" in cfg and cfg["drawer"]["enabled"]:
        return "drawer"
    return "lift"


def training_metrics(row, task):
    """Preserve flat JSONL on disk. Group charts by meaning in W&B."""
    result = {}
    for key, value in row.items():
        if key in ("iteration", "seconds", "steps", "sps", "active_steps", "skipped_batches"):
            group = "progress"
        elif key in ("loss", "kl", "lr", "std", "geometry_loss", "segmentation_loss"):
            group = "ppo"
        elif key in ("bonus", "visual_signal", "prediction_loss", "imitation_mse", "archive_return"):
            group = "exploration"
        elif key in ("easy_fraction", "easy_success", "workspace_success",
                     "curriculum_level", "rolling_success", "stage", "delay_ticks", "rule_strength"):
            group = "curriculum"
        elif key in ("success", "return", "grasp", "high", "peak_z", "short"):
            group = "train"
        else:
            group = task
            if task == "drawer":
                key = key.removeprefix("drawer_")
        if key == "peak_z":
            key = "peak_z_mm"
            value *= 1000
        result[f"{group}/{key}"] = value
    if "stage_success" in row:
        # Machine rehearsals have a different objective from the current stage.
        result["train/success_all"] = row["success"]
        result["train/success"] = result.pop(f"{task}/stage_success")
    return result


def evaluation(folder, task):
    """One deterministic final-policy score per condition, always a fraction.

    Paired replay counts successes through the training deadline. A full
    policy video can be longer, so keep its end-of-episode measures separate.
    """
    replay = folder/"eval_unassisted/metrics.json"
    if task == "lift" and replay.is_file():
        data = json.loads(replay.read_text())
        result = {"eval/worlds": data["worlds"], "eval/seed": data["eval_seed"]}
        if "episode_ticks" in data:
            result["eval/horizon_ticks"] = data["episode_ticks"]
        for mode in ("mean", "nominal", "sample", "reference_mean", "reference_nominal"):
            if mode not in data:
                continue
            prefix = "eval" if mode == "mean" else f"eval_{mode}"
            for key in ("ten", "short", "empty", "retry", "recovered", "table", "solver_limit"):
                metric = {"ten": "success", "table": "floor_before_success"}.get(key, key)
                result[f"{prefix}/{metric}"] = data[mode][key]/data["worlds"]
        return result

    pattern = ("eval_machine_final_*/metrics.json" if task == "sponge_machine"
               else "eval*_lift_policy*/metrics.json")
    result = {}
    # Repeated evaluations may use different seeds. Take the newest complete
    # row per condition as a unit so old optional fields cannot leak across runs.
    paths = sorted(folder.glob(pattern), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for path in paths:
        data = json.loads(path.read_text())
        if data["checkpoint"] != "final.pt":
            continue
        prefix = "eval_nominal" if data.get("nominal") else "eval"
        if prefix+"/success" in result:
            continue
        row = data["history"][-1]
        scores = {k: v for k, v in row.items() if isinstance(v, (int, float)) and k != "seconds"}
        scores.update(seed=data["seed"], worlds=data["worlds"], horizon_ticks=data["horizon"])
        if "stage" in row:
            scores["stage"] = row["stage"]
        if "by_deadline" in scores:
            scores["full_success"] = scores["success"]
            scores["success"] = scores.pop("by_deadline")
        elif "short" in scores:
            # Fixed-horizon lift trains for the short benchmark duration.
            scores["full_success"] = scores["success"]
            scores["success"] = scores["short"]
        for key, name in (("pinch", "grasp"), ("peak_mm", "peak_z_mm"), ("final", "retained")):
            if key in scores:
                scores[name] = scores.pop(key)
        result.update({f"{prefix}/{k}": v for k, v in scores.items()})
    return result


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
    ppo = cfg["ppo"]
    task = task_name(cfg)
    memory = policy_settings(cfg)["memory"]
    spread = "adaptive" if ppo["adaptive_spread"] else "global"
    origin = "scratch" if cfg["init_checkpoint"] is None else "transfer"
    if "parent_job" in cfg:
        origin = f"from{cfg['parent_job']}"
    if task == "drawer":
        label = cfg["drawer"].get("experiment", "delayed")
    elif task == "sponge_machine":
        label = cfg["machine"]["stage"]
        if cfg["machine"]["single_tray"]:
            label = "single_tray_" + label
    else:
        label = "staged" if cfg["curriculum"]["enabled"] else "fixed"
    cfg.update(task=task, experiment=label, origin=origin)
    tags = ["local" if local else "snellius", "wrist", task, memory, label, spread, origin]
    name = f"{task}-{label}-{memory}-{spread}-{origin}-rho{ppo['noise_rho']}-s{cfg['seed']}-{job}"
    if revision is None:
        revision = (folder/"commit.txt").read_text().strip()
    # Do not publish local paths to teacher or parent weights.
    cfg.pop("parent_run", None)
    for key in ("init_checkpoint", "init_decoder"):
        cfg[key] = cfg[key] is not None
    cfg["hiwonder"].pop("teacher", None)
    if local:
        run_id = "wrist-local-"+folder.name
    else:
        cfg["slurm_job"] = job
        run_id = "wrist-snellius-"+job
    cfg["revision"] = revision
    run = wandb.init(entity=settings["entity"], project=settings["project"], name=name,
                     id=run_id, resume="allow", mode="online", dir=str(folder),
                     config=cfg, tags=tags, save_code=False,
                     settings=wandb.Settings(console="off", disable_git=True, init_timeout=35))
    try:
        print("W&B", run.url, flush=True)
        (folder/"wandb-url.txt").write_text(run.url+"\n")
        run.define_metric("progress/steps")
        for group in ("train", "curriculum", "ppo", "exploration", task):
            run.define_metric(group+"/*", step_metric="progress/steps")
        first = run.step
        for row in history(path, done):
            if row["iteration"] >= first:
                run.log(training_metrics(row, task), step=row["iteration"])
        if done is not None and int(done.read_text()) != 0:
            raise RuntimeError(f"Slurm training or evaluation failed for {job}")
        run.summary.update(evaluation(folder, task))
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
