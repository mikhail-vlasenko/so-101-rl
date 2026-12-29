#!/usr/bin/env python3
"""Local FIFO queue worker for running multiple SO-101 jobs on one warm Colab GPU.

Reuses a single Colab runtime across back-to-back jobs (avoiding HTTP 503s and
cold setup between runs), downloads each run immediately on completion, keeps
the VM warm for a configurable idle grace window when the queue empties, and
always calls ``colab stop`` on idle timeout, Ctrl-C, SIGTERM, or error.

Usage:
    python3 colab/queue.py add --gpu L4 --run-name exp1 -- recipe=staged_drive
    python3 colab/queue.py add --gpu L4 --run-name exp2 -- recipe=interactions
    python3 colab/queue.py run --gpu L4 --idle-minutes 5
    python3 colab/queue.py status
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.submit import (
    SUPPORTED_GPUS,
    allocate_session,
    repo_root,
    resolve_published_revision,
    run_checked,
    run_on_session,
)

STATES = ("pending", "running", "done", "failed")


def queue_root(root: Path) -> Path:
    return root / "outputs" / "colab_queue"


def ensure_dirs(qroot: Path) -> dict[str, Path]:
    dirs = {state: qroot / state for state in STATES}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def enqueue_job(
    root: Path,
    *,
    gpu: str,
    revision: str,
    run_name: str | None,
    train_args: list[str],
    no_eval: bool = False,
    exec_timeout: float = 0.0,
) -> Path:
    """Validate revision and enqueue a job JSON under outputs/colab_queue/pending/."""
    repo_url, sha = resolve_published_revision(root, revision)
    now = datetime.now()
    stamp = now.strftime("%Y%m%d-%H%M%S-%f")
    name = run_name or f"colab-{gpu.lower()}-{now.strftime('%Y%m%d-%H%M%S')}"

    if (root / "outputs" / "policies" / name).exists():
        raise FileExistsError(f"Local run directory already exists: outputs/policies/{name}")

    dirs = ensure_dirs(queue_root(root))
    for state in ("pending", "running"):
        for existing in dirs[state].glob("*.json"):
            if json.loads(existing.read_text(encoding="utf-8"))["run_name"] == name:
                raise FileExistsError(f"Job '{name}' is already in {state}/")

    job_file = dirs["pending"] / f"{stamp}_{name}.json"
    payload = {
        "run_name": name,
        "gpu": gpu,
        "repo_url": repo_url,
        "revision": sha,
        "train_args": train_args,
        "no_eval": no_eval,
        "exec_timeout": exec_timeout,
        "enqueued_at": now.isoformat(timespec="seconds"),
    }
    _write_json_atomic(job_file, payload)
    return job_file


def claim_next_job(dirs: dict[str, Path], gpu: str) -> tuple[Path, dict] | None:
    """Atomically claim the oldest pending job matching ``gpu`` into running/."""
    for path in sorted(dirs["pending"].glob("*.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["gpu"] != gpu:
            continue
        target = dirs["running"] / path.name
        path.rename(target)
        return target, job
    return None


def _finish_job(running_path: Path, dest_dir: Path, job: dict, **extra) -> Path:
    updated = {**job, **extra, "finished_at": datetime.now().isoformat(timespec="seconds")}
    dest = dest_dir / running_path.name
    _write_json_atomic(dest, updated)
    running_path.unlink()
    return dest


def run_worker(
    root: Path,
    *,
    gpu: str,
    session: str | None = None,
    reuse_session: bool = False,
    idle_minutes: float = 5.0,
    retry_wait: float = 60.0,
    alloc_timeout: float = 3000.0,
    poll_seconds: float = 5.0,
) -> dict[str, int]:
    """Run all queued jobs for ``gpu`` on one warm VM with idle auto-stop."""
    if idle_minutes < 0 or poll_seconds <= 0:
        raise ValueError("idle_minutes must be nonnegative and poll_seconds positive")

    dirs = ensure_dirs(queue_root(root))
    first = claim_next_job(dirs, gpu)
    if first is None:
        print(f"[colab-queue] No pending {gpu} jobs in {dirs['pending']}.", flush=True)
        return {"done": 0, "failed": 0}

    session_name = session or f"so101-{gpu.lower()}-queue"
    counts = {"done": 0, "failed": 0}
    created = False
    current: tuple[Path, dict] | None = first

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        try:
            if reuse_session:
                print(f"[colab-queue] Reusing existing session '{session_name}'...", flush=True)
            else:
                allocate_session(
                    session_name, gpu, retry_wait=retry_wait, alloc_timeout=alloc_timeout
                )
            created = True
        except BaseException:
            # Return the unclaimed job to pending/ if allocation itself failed.
            running_path, _ = first
            if running_path.exists():
                running_path.rename(dirs["pending"] / running_path.name)
            raise

        while True:
            if current is None:
                current = claim_next_job(dirs, gpu)

            if current is None:
                if idle_minutes == 0:
                    break
                deadline = time.time() + idle_minutes * 60.0
                stop_at = datetime.fromtimestamp(deadline).strftime("%H:%M:%S")
                print(
                    f"[colab-queue] Queue empty; holding '{session_name}' warm for "
                    f"{idle_minutes:g}m (auto-stop at {stop_at})...",
                    flush=True,
                )
                while time.time() < deadline:
                    current = claim_next_job(dirs, gpu)
                    if current is not None:
                        print(
                            f"[colab-queue] New job '{current[1]['run_name']}' arrived; "
                            f"cancelling idle shutdown.",
                            flush=True,
                        )
                        break
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    time.sleep(min(poll_seconds, remaining))
                if current is None:
                    print(
                        f"[colab-queue] Idle timeout ({idle_minutes:g}m) reached.",
                        flush=True,
                    )
                    break

            running_path, job = current
            current = None
            print(
                f"[colab-queue] Starting '{job['run_name']}' ({job['revision'][:12]}) "
                f"on '{session_name}'",
                flush=True,
            )
            try:
                out_dir = run_on_session(
                    session_name,
                    root=root,
                    repo_url=job["repo_url"],
                    revision=job["revision"],
                    run_name=job["run_name"],
                    train_args=job["train_args"],
                    no_eval=job["no_eval"],
                    exec_timeout=job["exec_timeout"],
                )
            except KeyboardInterrupt:
                _finish_job(running_path, dirs["failed"], job, error="Interrupted by user/signal")
                counts["failed"] += 1
                raise
            except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
                print(f"[colab-queue] Job '{job['run_name']}' FAILED: {exc}", flush=True)
                _finish_job(running_path, dirs["failed"], job, error=str(exc))
                counts["failed"] += 1
            else:
                _finish_job(running_path, dirs["done"], job, output_dir=str(out_dir))
                counts["done"] += 1
                print(
                    f"[colab-queue] Finished '{job['run_name']}' "
                    f"(done={counts['done']}, failed={counts['failed']})",
                    flush=True,
                )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if created:
            print(f"[colab-queue] Stopping Colab session '{session_name}'...", flush=True)
            subprocess.run(["colab", "stop", "-s", session_name], check=False)
            run_checked(["colab", "usage"])

    return counts


def print_status(root: Path) -> None:
    dirs = ensure_dirs(queue_root(root))
    for state in STATES:
        files = sorted(dirs[state].glob("*.json"))
        print(f"{state} ({len(files)}):")
        for path in files:
            job = json.loads(path.read_text(encoding="utf-8"))
            err = f" — {job['error']}" if "error" in job else ""
            print(f"  - {job['run_name']} [{job['gpu']} {job['revision'][:8]}]{err}")


def clear_pending(root: Path) -> int:
    dirs = ensure_dirs(queue_root(root))
    removed = 0
    for path in dirs["pending"].glob("*.json"):
        path.unlink()
        removed += 1
    print(f"[colab-queue] Removed {removed} pending job(s).", flush=True)
    return removed


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Manage a local FIFO queue of SO-101 jobs on one warm Colab GPU."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="Validate and enqueue a training job.")
    add.add_argument("--gpu", default="L4", choices=SUPPORTED_GPUS)
    add.add_argument("--run-name", default=None)
    add.add_argument("--revision", default="HEAD")
    add.add_argument("--no-eval", action="store_true")
    add.add_argument("--exec-timeout", type=float, default=0.0)

    run = sub.add_parser("run", help="Allocate one GPU VM and drain queued jobs with idle auto-stop.")
    run.add_argument("--gpu", default="L4", choices=SUPPORTED_GPUS)
    run.add_argument("--session", default=None)
    run.add_argument(
        "--reuse-session",
        action="store_true",
        help="Attach to an already-running Colab session instead of allocating a new one.",
    )
    run.add_argument(
        "--idle-minutes",
        type=float,
        default=5.0,
        help="Minutes to hold the VM warm after the queue empties before stopping (0 = stop immediately, default: 5).",
    )
    run.add_argument("--retry-wait", type=float, default=60.0)
    run.add_argument("--alloc-timeout", type=float, default=3000.0)
    run.add_argument("--poll-seconds", type=float, default=5.0)

    sub.add_parser("status", help="Show queued, running, done, and failed jobs.")
    sub.add_parser("clear", help="Remove all pending jobs.")

    args, extra = parser.parse_known_args(argv)
    if args.command == "add":
        if extra and extra[0] == "--":
            extra = extra[1:]
        return args, extra
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args, []


def main(argv: list[str] | None = None) -> None:
    args, train_args = parse_args(sys.argv[1:] if argv is None else argv)
    root = repo_root()

    if args.command == "add":
        job_file = enqueue_job(
            root,
            gpu=args.gpu,
            revision=args.revision,
            run_name=args.run_name,
            train_args=train_args,
            no_eval=args.no_eval,
            exec_timeout=args.exec_timeout,
        )
        print(f"[colab-queue] Enqueued {job_file.name}", flush=True)
    elif args.command == "run":
        if shutil.which("colab") is None:
            raise RuntimeError(
                "`colab` CLI not found on PATH. Install with: uv tool install google-colab-cli"
            )
        run_worker(
            root,
            gpu=args.gpu,
            session=args.session,
            reuse_session=args.reuse_session,
            idle_minutes=args.idle_minutes,
            retry_wait=args.retry_wait,
            alloc_timeout=args.alloc_timeout,
            poll_seconds=args.poll_seconds,
        )
    elif args.command == "status":
        print_status(root)
    elif args.command == "clear":
        clear_pending(root)


if __name__ == "__main__":
    main()
