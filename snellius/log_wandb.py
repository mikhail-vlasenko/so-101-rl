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


def evaluation(folder):
    for path in folder.glob("eval_machine_final_*/metrics.json"):
        row = json.loads(path.read_text())["history"][-1]
        for key, value in row.items():
            if isinstance(value, (int, float)):
                yield f"eval/{row['stage']}/{key}", value
    replay = folder/"eval_unassisted/metrics.json"
    if replay.is_file():
        data = json.loads(replay.read_text())
        for mode in ("mean", "nominal", "sample", "reference_mean", "reference_nominal"):
            if mode in data:
                for key in ("ten", "short", "empty", "retry", "recovered", "table", "solver_limit"):
                    yield f"eval/{mode}/{key}", data[mode][key]/data["worlds"]
    else:
        for path in folder.glob("eval*_final_*_lift_policy*/metrics.json"):
            data = json.loads(path.read_text())
            for key, value in data["history"][-1].items():
                if isinstance(value, (int, float)):
                    yield "eval/policy/"+key, value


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
    kind = "adaptive" if ppo["adaptive_spread"] else "global"
    if "drive_session" in cfg:
        kind += "-fitted"
    name = f"lift-{kind}-std{ppo['std']}-rho{ppo['noise_rho']}-s{cfg['seed']}-{job}"
    if "parent_job" in cfg:
        name = f"lift-{kind}-full-dr-from-{cfg['parent_job']}-{job}"
    tags = ["local" if local else "snellius", "wrist", kind]
    if "drawer" in cfg and cfg["drawer"]["enabled"]:
        label = cfg["drawer"]["experiment"] if "experiment" in cfg["drawer"] else "delayed"
        origin = f"from{cfg['parent_job']}" if "parent_job" in cfg else "scratch"
        scale = f"std{ppo['std']}" if cfg["init_checkpoint"] is None else f"x{ppo['init_spread_multiplier']}"
        if "reset_spread" in ppo and ppo["reset_spread"]:
            scale = f"reset{ppo['std']}"
        if origin == "scratch" and cfg["init_checkpoint"] is not None:
            origin = "warm"
        name = f"drawer-{label}-{origin}-{kind}-{scale}-rho{ppo['noise_rho']}-s{cfg['seed']}-{job}"
        tags.extend(["drawer", label, origin])
    if "machine" in cfg and cfg["machine"]["enabled"]:
        origin = f"from{cfg['parent_job']}" if "parent_job" in cfg else "local-init" if cfg["init_checkpoint"] else "scratch"
        stage = cfg["machine"]["stage"]
        name = f"machine-{stage}-{origin}-gru-s{cfg['seed']}-{job}"
        tags.extend(["sponge_machine", "gru", stage, origin])
    if revision is None:
        revision = (folder/"commit.txt").read_text().strip()
    # Do not publish local paths to teacher or parent weights.
    cfg.pop("parent_run", None)
    for key in ("init_checkpoint", "init_decoder"):
        cfg[key] = cfg[key] is not None
    cfg["hiwonder"]["teacher"] = cfg["hiwonder"]["teacher"] is not None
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
        first = run.step
        for row in history(path, done):
            if row["iteration"] >= first:
                run.log(row, step=row["iteration"])
        for key, value in evaluation(folder):
            run.summary[key] = value
        if done is not None and int(done.read_text()) != 0:
            raise RuntimeError(f"Slurm training or evaluation failed for {job}")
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
