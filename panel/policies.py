"""Read policy artifacts without importing the training stack or loading weights.

Read outputs/policies and the historical outputs/wrist library by run name. The original
evaluator saved the history of all checkpoints and replayed final.pt. Newer
evaluations record their checkpoint explicitly. Only compare paired trials
within one evaluation, since the eligible subset can differ across seeds.
"""

import json
import re
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
import yaml
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse

from panel.registry import OLD_PROJECT, REPO_ROOT, REFINEMENT, ScriptSpec

ROOT = REPO_ROOT / ("outputs/wrist" if OLD_PROJECT else "outputs/policies")
CONDITIONS = ("live", "shift_live", "shift_frozen")
router = APIRouter()


def replay_conditions(evaluation: str):
    return ("live",) if evaluation.startswith("eval_drawer") else CONDITIONS


def child(parent: Path, name: str) -> Path:
    if not name or name.startswith(".") or Path(name).name != name or (parent / name).is_symlink():
        raise ValueError(f"Invalid artifact name {name!r}")
    return parent / name


def checkpoints(folder: Path) -> list[str]:
    steps = sorted((p.name for p in folder.glob("step*.pt") if re.fullmatch(r"step\d+\.pt", p.name)),
                   key=lambda name: int(name[4:-3]), reverse=True)
    return [name for name in ("final.pt", *steps, "initial.pt")
            if (folder / name).is_file() and not (folder / name).is_symlink()]


def policy_folder(name: str) -> Path:
    """Prefer current runs on name collisions, including unfinished runs."""
    path = child(ROOT, name)
    if path.exists() or OLD_PROJECT:
        return path
    legacy = ROOT.with_name("wrist")
    if legacy.is_dir() and not legacy.is_symlink():
        old = child(legacy, name)
        if old.is_dir():
            return old
    return path


def library() -> list[dict]:
    """Sort by training activity. Evaluations and selection files also touch the directory."""
    items = []
    legacy = ROOT.with_name("wrist")
    paths = list(ROOT.glob("*/config.yaml"))
    if not OLD_PROJECT and not legacy.is_symlink():
        paths.extend(p for p in legacy.glob("*/config.yaml")
                     if not (ROOT / p.parent.name).exists() and not (ROOT / p.parent.name).is_symlink())
    for path in paths:
        folder = path.parent
        if folder.is_symlink() or path.is_symlink() or folder.name.startswith("."):
            continue
        files = checkpoints(folder)
        artifacts = [path, *(folder / name for name in files)]
        log = folder / "train.jsonl"
        if log.is_file() and not log.is_symlink():
            artifacts.append(log)
        items.append(dict(name=folder.name, path=folder.relative_to(REPO_ROOT), files=files,
                          selected=(folder / "selection.json").is_file(),
                          modified=max(file.stat().st_mtime for file in artifacts)))
    return sorted(items, key=lambda p: (-p["modified"], p["name"]))


def training(folder: Path, checkpoint: str | None = None) -> dict | None:
    log = child(folder, "train.jsonl")
    if not log.is_file():
        return None
    # A running trainer may be in the middle of appending the last line.
    lines = log.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    if not lines:
        return None
    rows = [json.loads(line) for line in lines]
    last = rows[-1]
    if last["seconds"] <= 0:
        raise ValueError("Invalid training time")
    points = " ".join(f'{1000*r["seconds"]/last["seconds"]:.1f},'
                      f'{100*(1-r.get("metrics", r)["success"]):.2f}' for r in rows)
    # stepN.pt is named after the update, not the cumulative environment step.
    saved = None
    if checkpoint == "final.pt":
        saved = last
    elif checkpoint:
        saved = next((row for row in rows if "iteration" in row
                      and f"step{row['iteration']}.pt" == checkpoint), None)
    return dict(last=last, points=points, success=last.get("metrics", last)["success"],
                saved=saved, metrics=saved.get("metrics", saved) if saved else None)


def validation(folder: Path, files: list[str]) -> list[dict]:
    """Validation banks are independent of held-out, paired evaluations."""
    tables = []
    for filename, label in (("validation.json", "Validation"),
                            ("recovery_validation.json", "Recovery validation")):
        path = folder / filename
        if not path.is_file() or path.is_symlink():
            continue
        try:
            scores = json.loads(path.read_text())
        except json.JSONDecodeError:
            tables.append(dict(label=label, error=f"Incomplete {filename}"))
            continue
        rows = [(name, scores[name]) for name in files if name in scores]
        if rows:
            tables.append(dict(label=label, rows=rows))
    return tables


def evaluations(folder: Path) -> list[dict]:
    results = []
    for path in folder.glob("eval*/metrics.json"):
        dest = path.parent
        if dest.is_symlink() or path.is_symlink():
            continue
        try:
            metrics = json.loads(path.read_text())
        except json.JSONDecodeError:
            # metrics.json is published before the trial archives finish.
            results.append(dict(name=dest.name, error="Incomplete metrics.json"))
            continue
        if dest.name == "eval_unassisted" and isinstance(metrics, dict) and "mean" in metrics:
            # Paired audits store counts, with separate training and evaluation seeds.
            counts = metrics["mean"]
            n = metrics["worlds"]
            score = dict(success=counts["ten"]/n, floor=counts["table"]/n)
            metrics = dict(seed=metrics["eval_seed"], worlds=n, lift="Policy audit",
                           horizon=metrics.get("episode_ticks"), history=[score], audit=metrics)
        if not isinstance(metrics, dict) or not metrics.get("history"):
            results.append(dict(name=dest.name, error="Missing evaluation history"))
            continue
        video = dest / "rollouts.mp4"
        # Re-evaluating the same seed replaces the data, leaving an older MP4.
        rendered = (video.is_file() and not video.is_symlink()
                    and video.stat().st_mtime >= path.stat().st_mtime)
        results.append(dict(name=dest.name, metrics=metrics, score=metrics["history"][-1],
                            checkpoint=metrics.get("checkpoint", "final.pt"),
                            video=rendered,
                            frames=all((dest / f"{c}.npz").is_file() for c in replay_conditions(dest.name)),
                            modified=path.stat().st_mtime))
    return sorted(results, key=lambda e: (e.get("video", False), e.get("modified", 0)), reverse=True)


def drive_fits() -> dict[str, str]:
    fits = sorted((REPO_ROOT / "sysid_logs/sessions").glob("*/fit.json"), reverse=True)
    return {str(f.relative_to(REPO_ROOT)): f.parent.name for f in fits
            if re.fullmatch(r"[0-9-]+", f.parent.name) and not f.is_symlink()
            and not f.parent.is_symlink() and (f.parent / "complete").is_file()}


def dashboard(policy: str | None, checkpoint: str | None, evaluation: str | None,
              latest: bool, aliases: dict[Path, list[str]]) -> dict:
    policies = library()
    for item in policies:
        item["aliases"] = aliases.get(REPO_ROOT / item["path"], [])
    context = dict(policies=policies, modern=REFINEMENT, root=ROOT.relative_to(REPO_ROOT),
                   drive_fits=drive_fits())
    if not policies and policy is None:
        return context
    current = next((p for p in policies if p["name"] == policy), None) if policy else policies[0]
    if not current:
        raise HTTPException(404, "Unknown policy")
    folder = REPO_ROOT / current["path"]
    files = current["files"]
    results = evaluations(folder)
    if evaluation and not checkpoint:
        checkpoint = next((e.get("checkpoint") for e in results if e["name"] == evaluation), None)
    if checkpoint is None and files:
        checkpoint = files[0]
    if checkpoint is not None and checkpoint not in files:
        raise HTTPException(404, "Unknown policy checkpoint")
    context.update(current=current, checkpoint=checkpoint)
    try:
        raw_config = (folder / "config.yaml").read_text()
        config = yaml.safe_load(raw_config)
        if not isinstance(config, dict) or "size" not in config:
            return dict(context, error="Incomplete config.yaml")
        context.update(config=config, raw_config=raw_config, progress=training(folder, checkpoint),
                       weights=(folder / checkpoint).stat() if checkpoint else None,
                       validation=validation(folder, files))
    except (yaml.YAMLError, ValueError, KeyError) as exc:
        return dict(context, error=f"Cannot read training artifacts for {folder.name} — {exc}")
    matches = [e for e in results if "error" not in e and e["checkpoint"] == checkpoint]
    if evaluation:
        active = next((e for e in matches if e["name"] == evaluation), None)
        if not active:
            raise HTTPException(404, "Unknown evaluation for this checkpoint")
    elif latest:
        active = max(matches, key=lambda e: e["modified"], default=None)
    else:
        active = next(iter(matches), None)
    return dict(context, results=results, trial=active)


def check_launch(spec: ScriptSpec, values: dict[str, str]) -> None:
    """Validate policy actions from both the library and restart endpoint."""
    if spec.id == "video":
        folder = Path(values.get("folder", "").strip())
        policy = policy_folder(folder.parent.name)
        if folder.parent != policy.relative_to(REPO_ROOT):
            raise ValueError("Select an evaluation in the policy library")
        dest = child(policy, folder.name)
        if not folder.name.startswith("eval") or not child(dest, "metrics.json").is_file():
            raise ValueError("Missing evaluation metrics")
        if not all(child(dest, f"{c}.npz").is_file() for c in replay_conditions(dest.name)):
            raise ValueError("Missing trial data")
        return
    run = Path(values.get("run", "").strip())
    folder = policy_folder(run.name)
    if run != folder.relative_to(REPO_ROOT):
        raise ValueError(f"Use a run directory under {ROOT.relative_to(REPO_ROOT)}")
    fit = values.get("lift.drive_fit", "").strip()
    if fit and fit not in drive_fits():
        raise ValueError("Select a motor fit from a completed session")
    scale = values.get("lift.dynamics.scale", "").strip()
    if scale and not 0 <= float(scale) <= 1:
        raise ValueError("Dynamics scale must be between 0 and 1")
    if spec.id == "eval":
        if not child(folder, "config.yaml").is_file() or not child(folder, "train.jsonl").is_file():
            raise ValueError("Missing training log")
        files = checkpoints(folder)
        if REFINEMENT:
            if values.get("checkpoint") not in files:
                raise ValueError("Select an existing checkpoint")
        elif not {"initial.pt", "final.pt"}.issubset(files):
            raise ValueError("The original evaluator requires initial.pt and final.pt")
        return
    if values.get("recipe") and values.get("lift.start") == "close":
        raise ValueError("Staged recipes require workspace starts")
    job = values.get("lift.parent_job", "").strip()
    if values.get("recipe") == "continue_drive":
        if not re.fullmatch(r"[1-9][0-9]*", job) or values.get("init"):
            raise ValueError("Select a parent Snellius job for fitted continuation")
        parent = child(ROOT, f"snellius-{job}")
        if not all(child(parent, name).is_file() for name in ("final.pt", "segmentation.pt")):
            raise ValueError("Parent job requires final.pt and segmentation.pt")
    elif job:
        raise ValueError("Parent job requires the fitted continuation recipe")
    if values.get("lift.alignment") == "true" and values.get("lift.start") == "close":
        raise ValueError("The correction network requires workspace starts")
    if folder.exists():
        raise ValueError("Run directory already exists. Choose a new name.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run.name):
        raise ValueError("Use letters, numbers, dots, dashes or underscores in the run name")
    init = values.get("init", "").strip()
    if init or spec.id == "refine":
        path = Path(init)
        source = policy_folder(path.parent.name)
        if path.parent != source.relative_to(REPO_ROOT) or path.name not in checkpoints(source):
            raise ValueError("Select an existing policy checkpoint")
    for field in ("lift.seconds", "lift.ppo.lr", "lift.refine.generations", "lift.bank_size"):
        if values.get(field) and float(values[field]) <= 0:
            raise ValueError(f"{field} must be positive")


def artifact(policy: str, evaluation: str, file: str) -> Path:
    try:
        folder = child(policy_folder(policy), evaluation)
        path = child(folder, file)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not evaluation.startswith("eval") or not path.is_file():
        raise HTTPException(404, "Missing evaluation artifact")
    return path


@router.get("/wrist/{policy}/{evaluation}/{file}")
def media(policy: str, evaluation: str, file: str):
    if file not in ("rollouts.mp4", "frame0.png", "metrics.json"):
        raise HTTPException(404, "Unknown media")
    return FileResponse(artifact(policy, evaluation, file))


@router.get("/wrist/{policy}/{evaluation}/rgb/{index}")
def replay(policy: str, evaluation: str, index: int):
    """Pack a single trial into a lossless filmstrip for synchronized seeking."""
    strips = []
    trial = None
    outcomes = []
    try:
        for condition in replay_conditions(evaluation):
            with np.load(artifact(policy, evaluation, f"{condition}.npz"), allow_pickle=False) as data:
                rows = data["rows"]
                if not 0 <= index < len(rows):
                    raise HTTPException(404, "Unknown trial")
                row = int(rows[index])
                if trial is not None and row != trial:
                    raise HTTPException(409, "Trial IDs do not match")
                trial = row
                outcomes.append(bool(data["success"][row]))
                rgb = data["rgb"]
                if (rgb.ndim != 5 or rgb.shape[2] != rgb.shape[3] or rgb.shape[4] != 3
                        or rgb.dtype != np.uint8 or rgb.shape[1] != len(rows)):
                    raise HTTPException(409, "Invalid wrist frame dimensions")
                if strips and (rgb.shape[0], *rgb.shape[2:]) != strips[0].shape:
                    raise HTTPException(409, "Trial dimensions do not match")
                strips.append(rgb[:, index].copy())
    except (BadZipFile, EOFError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(409, "Trial archives incomplete or invalid") from exc
    frames = np.concatenate(strips, axis=2)
    ticks, height, width, channels = frames.shape
    ok, png = cv2.imencode(".png", frames.reshape(ticks * height, width, channels)[:, :, ::-1])
    if not ok:
        raise RuntimeError("Cannot encode RGB replay")
    return Response(png.tobytes(), media_type="image/png", headers={
        "X-Trial": str(trial), "X-Count": str(len(rows)), "X-Ticks": str(ticks),
        "X-Outcomes": json.dumps(outcomes)})
