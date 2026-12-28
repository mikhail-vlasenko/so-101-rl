"""Process lifecycle for panel-launched scripts.

One `Runner` owns every child process the panel starts: it enforces hardware
exclusivity (one serial-bus user, one camera user — including the panel's own
camera stream, which registers itself as an external holder), allocates stream
ports from a fixed pool, captures each child's merged stdout/stderr into a
ring buffer plus a log file under `logs/panel/`, and implements the two-stage
stop: SIGINT to the child's process group first (so the scripts' own handlers
can finish cleanup and save results), SIGKILL only after a grace period.

SQLite keeps the launch and exit record across sessions. A restored run
never owns a process, device or stream. A missing exit code means the panel
lost contact. Do not infer liveness or send signals from saved metadata.

Children run with `start_new_session=True`, so panel-process signals never
reach them, and with PYTHONUNBUFFERED so log lines arrive as they happen.
Only live goal-conditioned wrist runs get a pipe for prompt changes.
Streamed launches additionally get MUJOCO_GL=egl: offscreen rendering must
not depend on the panel host's display.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from panel.history import EXIT_PREFIX, PanelHistory
from panel.registry import PANEL_ROOT, REPO_ROOT, Resource, ScriptSpec, build_command, get_spec

PANEL_LOG_DIR = PANEL_ROOT / "logs" / "panel"
STREAM_PORTS = range(8801, 8820)
STOP_GRACE_S = 15.0
RING_BUFFER_LINES = 2000


class ResourceBusyError(Exception):
    """A required hardware resource is already held; message names the holder."""


@dataclass
class Run:
    run_id: str
    title: str
    spec: ScriptSpec | None  # unavailable for log-only history and incompatible projects
    argv: list[str]            # full argv including the interpreter
    values: dict[str, str]     # original form values, kept for restart
    proc: subprocess.Popen | None
    log_path: Path
    started_at: float
    stream_port: int | None
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=RING_BUFFER_LINES))
    total_lines: int = 0
    cond: threading.Condition = field(default_factory=threading.Condition)
    returncode: int | None = None
    stop_requested: bool = False

    @property
    def spec_id(self) -> str:
        return self.run_id.rsplit("-", 1)[0]

    @property
    def running(self) -> bool:
        return self.proc is not None and self.returncode is None

    def append_line(self, line: str) -> None:
        with self.cond:
            self.lines.append(line)
            self.total_lines += 1
            self.cond.notify_all()

    def lines_since(self, idx: int) -> tuple[list[str], int]:
        """Lines with index >= idx (clamped to what the ring still holds)."""
        if self.proc is None:
            # Read only on demand. Don't keep a 2,000-line buffer per archived job.
            if not self.log_path.is_file() or self.log_path.is_symlink():
                return (["panel: log file unavailable"] if idx == 0 else []), 1
            tail = deque(maxlen=RING_BUFFER_LINES)
            count = 0
            with self.log_path.open(errors="replace") as log:
                for count, line in enumerate(log, 1):
                    if count > idx:
                        tail.append(line.rstrip("\n"))
            return list(tail), count
        with self.cond:
            first = self.total_lines - len(self.lines)
            skip = max(0, idx - first)
            return list(self.lines)[skip:], self.total_lines

    def wait_lines(self, idx: int, timeout: float) -> tuple[list[str], int, bool]:
        """Block until lines beyond idx exist or the run finishes.

        Returns (new_lines, next_idx, finished)."""
        with self.cond:
            self.cond.wait_for(
                lambda: self.total_lines > idx or not self.running,
                timeout=timeout)
            new, next_idx = self.lines_since(idx)
            return new, next_idx, not self.running


class Runner:
    def __init__(self, python: str = sys.executable,
                 log_dir: Path | None = None,
                 stream_ports: range = STREAM_PORTS,
                 stop_grace_s: float = STOP_GRACE_S) -> None:
        self._python = python
        self.history = PanelHistory(PANEL_LOG_DIR if log_dir is None else log_dir)
        self._stream_ports = stream_ports
        self._stop_grace_s = stop_grace_s
        self._lock = threading.RLock()
        self._runs: dict[str, Run] = {}
        for row in self.history.load():
            run_id = row["run_id"]
            run = Run(
                run_id=run_id, title=row["title"], spec=None, argv=json.loads(row["argv"]),
                values=json.loads(row["form"]) if row["form"] is not None else {},
                proc=None, log_path=self.history.directory / f"{run_id}.log",
                started_at=row["started_at"], stream_port=row["stream_port"],
                returncode=row["returncode"], stop_requested=bool(row["stop_requested"]))
            self._runs[run_id] = run
            if row["project"] != str(REPO_ROOT):
                continue
            try:
                current = get_spec(run.spec_id)
            except KeyError:
                continue  # A removed script can still be viewed.
            # A script can keep its module name while retiring a launch mode.
            # Only restore restart controls for forms the current CLI accepts.
            try:
                build_command(current, run.values, stream_port=run.stream_port)
            except ValueError:
                continue
            if run.argv[1:3] == ["-m", current.module]:
                run.spec = current
        # Non-subprocess holders (the in-server camera stream). name -> resources.
        self._external_holders: dict[str, frozenset[Resource]] = {}

    # ---- resource accounting (single source of truth for exclusivity) ----

    def held_resources(self) -> dict[Resource, str]:
        """Resource -> human-readable holder name, for every live claim."""
        with self._lock:
            held: dict[Resource, str] = {}
            for run in self._runs.values():
                if run.running:
                    for r in run.spec.resources_for(run.values):
                        held[r] = f"run {run.run_id} ({run.spec.title})"
            for name, resources in self._external_holders.items():
                for r in resources:
                    held[r] = name
            return held

    def claim_external(self, name: str, resources: set[Resource]) -> None:
        """Claim resources for a non-subprocess holder; raises ResourceBusyError."""
        with self._lock:
            self._check_available(resources)
            self._external_holders[name] = frozenset(resources)

    def release_external(self, name: str) -> None:
        with self._lock:
            del self._external_holders[name]

    # ---- lifecycle ----

    def start(self, spec: ScriptSpec, values: dict[str, str], stream: bool) -> Run:
        # Check, allocate and publish atomically against concurrent requests
        # and camera claims, including while Popen releases the GIL.
        with self._lock:
            self._check_available(spec.resources_for(values))
            return self._spawn(spec, values, stream)

    def _check_available(self, resources: set[Resource] | tuple[Resource, ...]) -> None:
        held = self.held_resources()
        for r in resources:
            if r in held:
                raise ResourceBusyError(f"{r.value} is in use by {held[r]}")

    def _spawn(self, spec: ScriptSpec, values: dict[str, str], stream: bool) -> Run:
        stream_port = self._allocate_stream_port() if stream else None
        argv = [self._python, *build_command(spec, values, stream_port=stream_port)]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if spec.id in {"train", "eval"}:
            overlay = REPO_ROOT / "outputs/warp_bench/packages"
            if overlay.is_dir():
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(overlay), env.get("PYTHONPATH"))))
            env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
        if stream_port is not None or spec.id == "video":
            env["MUJOCO_GL"] = "egl"

        started_at = time.time()
        run_id = self.history.reserve(spec, argv, values, started_at, stream_port)
        log_path = self.history.directory / f"{run_id}.log"
        header = f"$ {' '.join(argv)}"
        with log_path.open("x") as log:
            log.write(header + "\n")

        prompts = spec.id == "wrist_rollout" and "--live" in argv and "--prompt" in argv
        proc = subprocess.Popen(
            argv, cwd=REPO_ROOT, env=env, start_new_session=True,
            stdin=subprocess.PIPE if prompts else subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        if prompts:
            os.set_blocking(proc.stdin.fileno(), False)
        run = Run(run_id=run_id, title=spec.title, spec=spec, argv=argv, values=values,
                  proc=proc, log_path=log_path, started_at=started_at,
                  stream_port=stream_port)
        run.append_line(header)
        self._runs[run_id] = run
        threading.Thread(target=self._read_output, args=(run,),
                         name=f"panel-reader-{run_id}", daemon=True).start()
        return run

    def _allocate_stream_port(self) -> int:
        used = {r.stream_port for r in self._runs.values()
                if r.running and r.stream_port is not None}
        for port in self._stream_ports:
            if port not in used:
                return port
        raise ResourceBusyError(
            f"no free stream ports in {self._stream_ports.start}-{self._stream_ports.stop - 1}")

    def _read_output(self, run: Run) -> None:
        with run.log_path.open("a") as log_file:
            for line in run.proc.stdout:
                line = line.rstrip("\n")
                log_file.write(line + "\n")
                log_file.flush()
                run.append_line(line)
            code = run.proc.wait()
            footer = f"{EXIT_PREFIX}{code}"
            log_file.write(footer + "\n")
        try:
            self.history.finish(run.run_id, code)
        finally:
            with run.cond:
                if run.proc.stdin is not None:
                    run.proc.stdin.close()
                run.returncode = code
                run.append_line(footer)

    def prompt(self, run_id: str, text: str) -> None:
        run = self.get(run_id)
        with run.cond:
            if (run.spec_id != "wrist_rollout" or not run.running or run.stop_requested
                    or run.proc.stdin is None):
                raise ValueError("No active live wrist prompt channel")
            if not text.strip() or len(text.splitlines()) != 1:
                raise ValueError("Expected one nonempty prompt")
            os.write(run.proc.stdin.fileno(), (text.strip()+"\n").encode())

    def stop(self, run_id: str) -> Run:
        """SIGINT the run's process group; SIGKILL after the grace period."""
        run = self.get(run_id)
        if not run.running or run.proc.returncode is not None:
            return run
        run.stop_requested = True
        run.append_line("panel: stop requested, sending SIGINT")
        try:
            os.killpg(run.proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass  # exited between the running check and the signal
        else:
            threading.Thread(target=self._kill_after_grace, args=(run,),
                             name=f"panel-grace-{run_id}", daemon=True).start()
        self.history.request_stop(run_id)
        return run

    def _kill_after_grace(self, run: Run) -> None:
        deadline = time.monotonic() + self._stop_grace_s
        while time.monotonic() < deadline:
            if not run.running:
                return
            time.sleep(0.1)
        if run.running and run.proc.returncode is None:
            run.append_line(
                f"panel: still alive {self._stop_grace_s:.0f}s after SIGINT, sending SIGKILL")
            try:
                os.killpg(run.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # exited in the same instant

    def get(self, run_id: str) -> Run:
        with self._lock:
            return self._runs[run_id]

    def runs(self, live_only: bool = False) -> list[Run]:
        """Newest first. Most status polls need only the live jobs."""
        with self._lock:
            return sorted((r for r in self._runs.values() if not live_only or r.running),
                          key=lambda r: r.started_at, reverse=True)

    def shutdown(self) -> None:
        """Stop every live run (used at panel exit)."""
        live = self.runs(live_only=True)
        for run in live:
            self.stop(run.run_id)
        # Give readers time to commit exits before uvicorn discards this worker.
        deadline = time.monotonic() + self._stop_grace_s + 2
        for run in live:
            with run.cond:
                run.cond.wait_for(lambda: not run.running, timeout=deadline - time.monotonic())
