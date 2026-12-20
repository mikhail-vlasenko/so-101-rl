"""FastAPI control panel: pages + JSON API over the Runner.

No auth, no TLS: anything reachable on the panel port can launch scripts,
including ones that move the real arm. Localhost-only by default.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, StrictBool

from panel import motion, policies
from snellius import ledger
from real.twin.constants import SERVO_ACCEL
from panel.trial_plan import CONFIG as TRIAL_CONFIG, MANUAL
from real.diagnostics.trial_config import pan_gains
from src.units import raw_units_to_rad
from panel.camera_service import CameraService, default_settings
from panel.registry import (
    PAGES,
    REPO_ROOT,
    SCRIPTS, OLD_PROJECT, POLICY_ACTIONS,
    Resource,
    ScriptSpec,
    get_spec,
    validate_registry,
)
from panel.runner import ResourceBusyError, Run, Runner
from panel.settings import SettingsStore
from panel.streamer import STREAM_BOUNDARY

PANEL_DIR = Path(__file__).resolve().parent

PAGE_TITLES = {
    "train": "Train",
    "sim": "Sim",
    "real": "Real arm",
    "camera": "Camera",
    "sysid": "System ID",
}

# Browsable artifact roots for /files/{root}/... — nothing outside these.
FILE_ROOTS = {
    "rollouts": REPO_ROOT / "rollouts",
    "sysid_logs": REPO_ROOT / "sysid_logs",
    "logs": REPO_ROOT / "logs",
}

SSE_KEEPALIVE_S = 15.0
ALIAS_FIELD_LIMIT = 512


def static_version() -> str:
    """Cache-buster for the /static URLs: newest mtime under panel/static.

    Templates are re-read from disk on every render but the browser happily
    keeps a cached panel.js, so without this a new template can run old JS —
    which fails silently (missing element ids) instead of loudly.
    """
    return str(max(int(p.stat().st_mtime) for p in (PANEL_DIR / "static").iterdir()))


class Review(BaseModel):
    confirm_hardware: StrictBool = False


class Launch(Review):
    values: dict[str, str]
    stream: bool = False


class PolicyAliases(BaseModel):
    aliases: str = Field(max_length=ALIAS_FIELD_LIMIT)


class WristCamera(BaseModel):
    device: int = Field(ge=0)


def hardware(spec: ScriptSpec) -> bool:
    return Resource.SERIAL in spec.resources and spec.page in ("real", "sysid")


def run_summary(run: Run) -> dict:
    query = {}
    if run.spec is not None and run.spec_id == "video":
        folder = Path(run.values["folder"])
        query = {"policy": folder.parent.name, "evaluation": folder.name}
    elif run.spec is not None and run.spec_id in ("train", "eval", "refine"):
        query["policy"] = Path(run.values["run"]).name
        if run.values.get("checkpoint"):
            query["checkpoint"] = run.values["checkpoint"]
        if run.spec_id == "eval":
            query["latest"] = "true"
    return {
        "run_id": run.run_id,
        "spec_id": run.spec_id,
        "title": run.title,
        "running": run.running,
        "returncode": run.returncode,
        "stop_requested": run.stop_requested,
        "started_at": run.started_at,
        "uptime_s": (time.time() - run.started_at) if run.running else None,
        "stream_port": run.stream_port,
        "argv": run.argv,
        "hardware": run.spec is not None and hardware(run.spec),
        "policy": query.get("policy"),
        "policy_url": "/?" + urlencode(query) if query else None,
    }


def create_app(runner: Runner | None = None) -> FastAPI:
    validate_registry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # On shutdown — including a --reload restart — SIGINT every live run
        # (so scripts can clean up and save) and release the camera device.
        yield
        app.state.runner.shutdown()
        app.state.camera.stop()  # no-op when the stream was never started

    app = FastAPI(title="SO-101 panel", lifespan=lifespan)
    app.state.runner = runner if runner is not None else Runner()
    app.include_router(policies.router)
    app.include_router(motion.router)
    defaults = yaml.safe_load((REPO_ROOT / "conf/config.yaml").read_text())["wrist" if OLD_PROJECT else "lift"]
    rewards = [arg for arg in get_spec("train").args
               if arg.name.startswith("lift.reward.") and arg.name.split(".")[-1] in defaults["reward"]]
    app.state.camera = CameraService(app.state.runner)
    app.state.settings = SettingsStore()

    templates = Jinja2Templates(directory=str(PANEL_DIR / "templates"))
    templates.env.filters["local_time"] = lambda stamp: time.strftime(
        "%d %b %Y · %H:%M", time.localtime(stamp))
    templates.env.globals.update(static_v=static_version(), hardware=hardware,
                                 project=REPO_ROOT, wrist_size=defaults["size"],
                                 defaults=defaults, rewards=rewards)
    app.mount("/static", StaticFiles(directory=str(PANEL_DIR / "static")), name="static")

    @app.exception_handler(ResourceBusyError)
    async def busy_handler(request: Request, exc: ResourceBusyError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    # ---- pages ----

    def page_ctx(active: str) -> dict:
        return {"active": active, "page_titles": PAGE_TITLES}

    @app.get("/")
    def dashboard(request: Request, policy: str | None = None,
                  checkpoint: str | None = None, evaluation: str | None = None,
                  latest: bool = False):
        aliases = app.state.runner.history.aliases()
        data = policies.dashboard(policy, checkpoint, evaluation, latest, aliases)
        return templates.TemplateResponse(request, "policies.html", {
            **page_ctx("policies"), **data, "alias_limit": ALIAS_FIELD_LIMIT})

    @app.post("/api/policies/{policy}/aliases")
    def save_aliases(policy: str, body: PolicyAliases):
        try:
            folder = policies.policy_folder(policy)
            config = policies.child(folder, "config.yaml")
        except ValueError as exc:
            raise HTTPException(404, "Unknown policy") from exc
        if not config.is_file():
            raise HTTPException(404, "Unknown policy")
        aliases = []
        seen = set()
        for name in body.aliases.split(","):
            name = name.strip()
            if name and name.casefold() not in seen:
                aliases.append(name)
                seen.add(name.casefold())
        app.state.runner.history.set_aliases(folder, aliases)
        return {"aliases": aliases}

    @app.get("/wrist/{policy}/progress")
    def progress(request: Request, policy: str, checkpoint: str | None = None):
        try:
            folder = policies.policy_folder(policy)
            data = policies.training(folder, checkpoint)
        except (ValueError, KeyError) as exc:
            raise HTTPException(409, f"Cannot read training log — {exc}") from exc
        return templates.TemplateResponse(request, "_progress.html", {"progress": data})

    @app.get("/runs")
    def runs_page(request: Request):
        return templates.TemplateResponse(
            request, "dashboard.html", page_ctx("runs"))

    @app.get("/cluster")
    def cluster(request: Request):
        data = ledger.snapshot(ledger.STATE)
        root = ledger.STATE / "results"
        # A manually launched job may have many named cases and no ledger entry.
        histories = sorted([*root.glob("*/train.jsonl"), *root.glob("*/*/train.jsonl")],
                           key=lambda path: path.stat().st_mtime, reverse=True)
        synced = [(path.parent.relative_to(root), policies.training(path.parent))
                  for path in histories if not path.is_symlink() and path.resolve().is_relative_to(root.resolve())]
        return templates.TemplateResponse(
            request, "cluster.html", {**page_ctx("cluster"), **data, "synced": synced})

    @app.get("/page/{page}")
    def scripts_page(request: Request, page: str):
        if page not in PAGES or page == "camera":
            raise HTTPException(404, f"unknown page {page!r}")
        specs = [s for s in SCRIPTS if s.page == page and s.id not in POLICY_ACTIONS]
        return templates.TemplateResponse(
            request, "scripts_page.html",
            {**page_ctx(page), "specs": specs, "page_title": PAGE_TITLES[page]})

    @app.get("/motion")
    def motion_page(request: Request):
        return templates.TemplateResponse(
            request, "motion.html",
            {**page_ctx("motion"), "accel": SERVO_ACCEL, "trial_config": TRIAL_CONFIG, "manual_stages": MANUAL,
             "pan_gains": pan_gains(TRIAL_CONFIG),
             "degrees_per_raw": math.degrees(raw_units_to_rad(1))})

    @app.get("/camera")
    def camera_page(request: Request):
        specs = [s for s in SCRIPTS if s.page == "camera"]
        return templates.TemplateResponse(
            request, "camera.html",
            {**page_ctx("camera"), "specs": specs,
             "camera_defaults": default_settings()})

    @app.get("/artifacts")
    def artifacts_page(request: Request):
        rollout_dir = FILE_ROOTS["rollouts"]
        rollouts = []
        if rollout_dir.is_dir():
            for png in sorted(rollout_dir.glob("*.png"),
                              key=lambda p: p.stat().st_mtime, reverse=True):
                csv = png.with_suffix(".csv")
                rollouts.append({
                    "png": png.name,
                    "csv": csv.name if csv.exists() else None,
                    "mtime": time.strftime("%Y-%m-%d %H:%M",
                                           time.localtime(png.stat().st_mtime)),
                })
        sysid_dir = FILE_ROOTS["sysid_logs"]
        sysid_plots = []
        if (sysid_dir / "plots").is_dir():
            sysid_plots = sorted(p.name for p in (sysid_dir / "plots").glob("*.png"))
        report = sysid_dir / "report.tsv"
        report_text = report.read_text() if report.exists() else None

        checkpoints = []
        logs_dir = FILE_ROOTS["logs"]
        for d in sorted(logs_dir.glob("*_*")):
            ckpt_dir = d / "checkpoints"
            if not ckpt_dir.is_dir():
                continue
            zips = sorted(ckpt_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime)
            checkpoints.append({
                "log_dir": d.name,
                "count": len(zips),
                "latest": zips[-1].name if zips else None,
                "has_best": (d / "best_model.zip").exists(),
            })
        return templates.TemplateResponse(
            request, "artifacts.html",
            {**page_ctx("artifacts"), "rollouts": rollouts,
             "sysid_plots": sysid_plots, "report_text": report_text,
             "checkpoints": checkpoints})

    @app.get("/run/{run_id}")
    def run_page(request: Request, run_id: str):
        try:
            run = app.state.runner.get(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return templates.TemplateResponse(
            request, "run.html", {**page_ctx(run.spec.page if run.spec else "runs"), "run": run,
                                  "summary": run_summary(run)})

    # ---- API ----

    def launch(spec: ScriptSpec, body: Launch):
        if hardware(spec) and not body.confirm_hardware:
            raise HTTPException(409, "Confirm the serial device and hardware action first")
        if hardware(spec) and body.values.get("model", "").strip().lower().endswith(".pt"):
            raise HTTPException(400, "Wrist weights are simulation-only. Select an SB3 .zip checkpoint.")
        try:
            if spec.id in POLICY_ACTIONS:
                policies.check_launch(spec, body.values)
            run = app.state.runner.start(spec, body.values, stream=body.stream)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"run_id": run.run_id, "stream_port": run.stream_port}

    @app.post("/api/run/{spec_id}")
    def api_run(spec_id: str, body: Launch):
        try:
            spec = get_spec(spec_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return launch(spec, body)

    @app.post("/api/stop/{run_id}")
    def api_stop(run_id: str):
        try:
            run = app.state.runner.stop(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return run_summary(run)

    @app.post("/api/restart/{run_id}")
    def api_restart(run_id: str, review: Review | None = None):
        """Relaunch a finished run with its original values (fresh stream port)."""
        try:
            old = app.state.runner.get(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}")
        if old.running:
            raise HTTPException(409, f"run {run_id} is still running")
        if old.spec is None or old.returncode is None:
            raise HTTPException(409, "This run is read-only. Start a new run from its script page.")
        return launch(old.spec, Launch(values=old.values, stream=old.stream_port is not None,
                                       confirm_hardware=review is not None and review.confirm_hardware))

    @app.get("/api/status")
    def api_status(live_only: bool = False):
        return {
            "runs": [run_summary(r) for r in app.state.runner.runs(live_only=live_only)],
            "camera_streaming": app.state.camera.is_running(),
            "camera_mode": app.state.camera.mode,
            "camera_error": app.state.camera.error,
            "holders": {r.value: name for r, name in app.state.runner.held_resources().items()},
        }

    @app.get("/api/logs/{run_id}")
    def api_logs(run_id: str, request: Request, start: int = 0):
        try:
            run = app.state.runner.get(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}")

        def event_stream():
            idx = start
            while True:
                lines, idx, finished = run.wait_lines(idx, timeout=SSE_KEEPALIVE_S)
                for line in lines:
                    yield f"data: {json.dumps(line)}\n\n"
                if finished:
                    yield f"event: done\ndata: {json.dumps(run.returncode)}\n\n"
                    return
                if not lines:
                    yield ": keepalive\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/checkpoints/{log_dir}")
    def api_checkpoints(log_dir: str):
        if "/" in log_dir or log_dir.startswith("."):
            raise HTTPException(400, "bad log dir")
        base = FILE_ROOTS["logs"] / log_dir
        options = ["latest", "best"]
        # Promoted/named checkpoints live directly in the log dir (e.g.
        # stage4_light_run222.zip); auto-saved ones live under checkpoints/.
        # List both so either is selectable, newest first within each group.
        for src in (base, base / "checkpoints"):
            if src.is_dir():
                zips = sorted((p for p in src.glob("*.zip") if p.name != "best_model.zip"),
                              key=lambda p: p.stat().st_mtime, reverse=True)
                options += [str(p.relative_to(REPO_ROOT)) for p in zips]
        return {"log_dir": log_dir, "options": options,
                "exists": base.is_dir(), "has_best": (base / "best_model.zip").exists()}

    # ---- ui settings (form-field persistence) ----

    @app.get("/api/settings")
    async def api_settings():
        return app.state.settings.all()

    @app.post("/api/settings")
    async def api_settings_set(request: Request):
        body = await request.json()
        if body["field"] == "execute":
            raise HTTPException(400, "Execution permission cannot be saved")
        app.state.settings.set(body["scope"], body["field"], body["value"])
        return {"ok": True}

    @app.post("/api/settings/reset")
    async def api_settings_reset():
        app.state.settings.reset()
        return {"ok": True}

    # ---- camera ----

    @app.post("/api/camera/wrist")
    def api_camera_wrist(body: WristCamera):
        try:
            app.state.camera.start_wrist(body.device, defaults["size"])
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {"streaming": True, "device": body.device}

    @app.post("/api/camera/start")
    def api_camera_start(body: dict):
        defaults = default_settings()
        family = body.get("family") or "aruco"
        exposure = int(body["exposure"]) if str(body.get("exposure", "")).strip() else defaults["exposure"]
        gain = int(body["gain"]) if str(body.get("gain", "")).strip() else defaults["gain"]
        try:
            app.state.camera.start(family, exposure, gain)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:   # a rig camera isn't connected
            raise HTTPException(503, str(e))
        return {"streaming": True, "family": family, "exposure": exposure, "gain": gain}

    @app.post("/api/camera/stop")
    def api_camera_stop():
        app.state.camera.stop()
        return {"streaming": False}

    @app.post("/api/camera/exposure")
    async def api_camera_exposure(request: Request):
        body = await request.json()
        if app.state.camera.mode != "stereo":
            raise HTTPException(409, "camera stream is not running")
        app.state.camera.set_exposure(int(body["value"]))
        return {"exposure": app.state.camera.exposure}

    @app.post("/api/camera/gain")
    async def api_camera_gain(request: Request):
        body = await request.json()
        if app.state.camera.mode != "stereo":
            raise HTTPException(409, "camera stream is not running")
        app.state.camera.set_gain(int(body["value"]))
        return {"gain": app.state.camera.gain}

    @app.get("/camera/stream/{name}")
    def camera_stream(name: str):
        camera = app.state.camera
        if name not in camera.boxes:
            raise HTTPException(404, f"unknown camera {name!r}")
        if not camera.is_running():
            raise HTTPException(503, "camera stream is not running")
        box = camera.boxes[name]

        def mjpeg():
            seq = 0
            while camera.is_running() and camera.boxes.get(name) is box:
                frame = box.wait_newer(seq, timeout=1.0)
                if frame is None:
                    continue
                jpeg, seq = frame
                yield (f"--{STREAM_BOUNDARY}\r\n"
                       f"Content-Type: image/jpeg\r\n"
                       f"Content-Length: {len(jpeg)}\r\n\r\n").encode() + jpeg + b"\r\n"

        return StreamingResponse(
            mjpeg(),
            media_type=f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}")

    @app.get("/files/{root}/{path:path}")
    def files(root: str, path: str):
        if root not in FILE_ROOTS:
            raise HTTPException(404, f"unknown file root {root!r}")
        base = FILE_ROOTS[root]
        target = (base / path).resolve()
        if not target.is_relative_to(base.resolve()):
            raise HTTPException(403, "path escapes the artifact root")
        if not target.is_file():
            raise HTTPException(404, f"{root}/{path} not found")
        return FileResponse(target)

    return app
