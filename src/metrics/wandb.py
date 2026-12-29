"""Direct W&B logging for training, evaluation, and run backfills.

Runs without PyTorch, Hydra, or the simulator. ``WandbLogger`` logs live
training updates from ``src.training.runner``; ``log_evaluation`` attaches
final held-out evaluation summaries from ``src.eval`` and ``src.lift_replay``
to the same W&B run; ``python -m src.metrics.wandb RUN_DIR`` backfills a
completed run directory offline.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from src.metrics.schema import (GROUPS, KEYS, SORT_SUCCESS, Milestones, evaluation_metrics,
                                run_config, training_metrics)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _wandb_settings(wandb_cfg=None):
    if wandb_cfg is None:
        wandb_cfg = yaml.safe_load((REPO_ROOT / "conf/config.yaml").read_text())["wandb"]
    return {
        "entity": wandb_cfg["entity"],
        "project": wandb_cfg["project"],
        "enabled": bool(wandb_cfg["enabled"]),
    }


def _is_enabled(raw_cfg, settings):
    if os.environ.get("WANDB_MODE") == "disabled":
        return False
    if not settings["enabled"]:
        return False
    updates = raw_cfg.get("updates")
    if updates is not None and updates <= 2:
        return False
    return True


def _run_identity(folder):
    name = folder.name
    if name.startswith("snellius-") and name.removeprefix("snellius-").isdecimal():
        job = name.removeprefix("snellius-")
        source, default_id, slurm_job = "snellius", f"wrist-snellius-{job}", job
    elif os.environ.get("SO101_COLAB") == "1" or name.startswith("colab-"):
        source, slurm_job = "colab", None
        default_id = f"wrist-{name}" if name.startswith("colab-") else f"wrist-colab-{name}"
    else:
        source, slurm_job = "local", None
        default_id = f"wrist-local-{name}"

    id_file = folder / "wandb-id.txt"
    run_id = id_file.read_text().strip() if id_file.is_file() else default_id
    return source, run_id, slurm_job


def _resolve_revision(folder, revision=None):
    if revision:
        return revision
    env_rev = os.environ.get("SO101_REVISION", "").strip()
    if env_rev:
        return env_rev
    commit_file = folder / "commit.txt"
    if commit_file.is_file():
        return commit_file.read_text().strip()
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def evaluation(folder, task):
    """Select a single final checkpoint and seed for the entire evaluation matrix."""
    replay = folder / "eval_unassisted/metrics.json"
    if task == "lift" and replay.is_file():
        data = json.loads(replay.read_text())
        result = evaluation_metrics(data)
        for key in ("empty", "retry", "recovered", "solver_limit"):
            result["eval_lift/" + key] = data["mean"][key] / data["worlds"]
        for mode in ("reference_mean", "reference_nominal"):
            if mode not in data:
                continue
            for key in ("ten", "short", "empty", "retry", "recovered", "table", "solver_limit"):
                metric = {"ten": "success", "table": "floor_before_success"}.get(key, key)
                result[f"eval_{mode}/{metric}"] = data[mode][key] / data["worlds"]
        return result

    pattern = {
        "sponge_machine": "eval_machine_final_*/metrics.json",
        "sort": "eval_sort_final_*/metrics.json",
    }.get(task, "eval*_lift_policy*/metrics.json")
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


def _open_run(folder, raw_cfg, settings, *, revision=None):
    import wandb

    cfg = run_config(dict(raw_cfg))
    task = cfg["task"]
    source, run_id, slurm_job = _run_identity(folder)
    tags = [source, "wrist", task, cfg["memory"], cfg["experiment"],
            cfg["action_spread"], cfg["origin"]]
    if slurm_job is not None:
        cfg["slurm_job"] = slurm_job
    resolved_revision = _resolve_revision(folder, revision)
    if resolved_revision:
        cfg["revision"] = resolved_revision

    url_file = folder / "wandb-url.txt"
    id_file = folder / "wandb-id.txt"
    # Leave the existing display name alone on resume.
    name = None if url_file.exists() else cfg.get("run_name") or cfg["experiment"]
    run = wandb.init(
        entity=settings["entity"],
        project=settings["project"],
        name=name,
        id=run_id,
        resume="allow",
        mode="online",
        dir=str(folder),
        config=cfg,
        tags=tags,
        save_code=False,
        settings=wandb.Settings(console="off", disable_git=True, init_timeout=35),
    )
    print("W&B", run.url, flush=True)
    url_file.write_text(run.url + "\n")
    id_file.write_text(run_id + "\n")
    axis = KEYS["seconds"]
    run.define_metric(axis)
    for group in (*GROUPS, task):
        run.define_metric(group + "/*", step_metric=axis)
    if task == "sort":
        run.define_metric(SORT_SUCCESS + "/*", step_metric=axis)
    return run, cfg


class WandbLogger:
    """Context manager that streams PPO updates and milestones directly to W&B."""

    def __init__(self, folder, wandb_cfg=None, *, revision=None):
        self.folder = Path(folder).resolve()
        self.settings = _wandb_settings(wandb_cfg)
        self.revision = revision
        self.run = None
        self.task = None
        self.milestones = None

    def __enter__(self):
        raw_cfg = yaml.safe_load((self.folder / "config.yaml").read_text())
        if not _is_enabled(raw_cfg, self.settings):
            return self
        self.run, cfg = _open_run(self.folder, raw_cfg, self.settings, revision=self.revision)
        self.task = cfg["task"]
        self.milestones = Milestones(cfg)
        return self

    def log(self, row):
        if self.run is None:
            return
        self.milestones.observe(row)
        self.run.log(training_metrics(row, self.task), step=row["iteration"])

    def __exit__(self, exc_type, exc, tb):
        if self.run is None:
            return
        try:
            if self.milestones.summary:
                self.run.summary.update(self.milestones.summary)
        finally:
            self.run.finish(exit_code=int(exc_type is not None))


def log_evaluation(folder, wandb_cfg=None):
    """Resume a run's W&B entry and update its summary with final eval scores."""
    folder = Path(folder).resolve()
    if not ((folder / "wandb-id.txt").is_file() or (folder / "wandb-url.txt").is_file()):
        return
    raw_cfg = yaml.safe_load((folder / "config.yaml").read_text())
    settings = _wandb_settings(wandb_cfg)
    if not _is_enabled(raw_cfg, settings):
        return
    task = run_config(dict(raw_cfg))["task"]
    scores = evaluation(folder, task)
    if not scores:
        return
    run, _ = _open_run(folder, raw_cfg, settings)
    try:
        run.summary.update(scores)
    finally:
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


def publish(folder, revision=None):
    """Backfill a completed run directory (training history + final evaluation) to W&B."""
    folder = Path(folder).resolve()
    path = folder / "train.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw_cfg = yaml.safe_load((folder / "config.yaml").read_text())
    settings = _wandb_settings()
    if not _is_enabled(raw_cfg, settings):
        return
    run, cfg = _open_run(folder, raw_cfg, settings, revision=revision)
    task = cfg["task"]
    milestones = Milestones(cfg)
    try:
        first = run.step
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    raise ValueError(f"Incomplete final record in {path}")
                row = json.loads(line)
                milestones.observe(row)
                if row["iteration"] >= first:
                    run.log(training_metrics(row, task), step=row["iteration"])
        run.summary.update({**milestones.summary, **evaluation(folder, task)})
    finally:
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="completed run directory to backfill")
    parser.add_argument("--revision", help="Git commit SHA to record on the W&B run")
    args = parser.parse_args()
    publish(args.folder, args.revision)
