#!/usr/bin/env python3
"""Run an SO-101 Warp/TorchRL training job on a Google Colab GPU via ``colab`` CLI.

Mirrors the Snellius workflow: commit and push to ``origin``, then run that exact
published revision on a Colab GPU runtime. The remote VM clones/fetches from the
public GitHub remote, checks out the pinned commit SHA, provisions the Python
3.12 environment, executes ``src.train`` (and ``src.eval`` unless ``--no-eval``
is passed), downloads the run directory into ``outputs/policies/<run_name>``,
and stops the VM unless ``--keep`` is requested.

Usage:
    python3 colab/submit.py --gpu L4 -- lift.updates=10
    python3 colab/submit.py --gpu A100 --run-name colab-staged-s1 -- lift.seconds=600
"""

import argparse
from datetime import datetime
import json
import netrc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time


SUPPORTED_GPUS = ("T4", "L4", "G4", "A100", "H100")
WANDB_NETRC_HOSTS = ("api.forge.coreweave.com", "api.wandb.ai")
CAPACITY_ERRORS = ("HTTP 503", "Allocation refused")


def run_checked(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def allocate_session(
    session: str, gpu: str, *, retry_wait: float = 60.0, alloc_timeout: float = 3000.0
) -> None:
    """Provision a Colab GPU runtime, retrying transient capacity errors up to alloc_timeout."""
    if retry_wait < 0 or alloc_timeout < 0:
        raise ValueError("retry_wait and alloc_timeout must be nonnegative")
    cmd = ["colab", "new", "-s", session, "--gpu", gpu]
    if retry_wait == 0 or alloc_timeout == 0:
        run_checked(cmd)
        return
    deadline = time.monotonic() + alloc_timeout
    attempt = 0
    while True:
        attempt += 1
        print(f"+ {' '.join(cmd)} (attempt {attempt})", flush=True)
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if result.stdout:
            sys.stdout.write(result.stdout)
            sys.stdout.flush()
        if result.returncode == 0:
            return
        retryable = any(marker in (result.stdout or "") for marker in CAPACITY_ERRORS)
        remaining = deadline - time.monotonic()
        if not retryable or remaining <= 0:
            raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout)
        sleep_s = min(retry_wait, remaining)
        stamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[colab-submit] {stamp} {gpu} unavailable (attempt {attempt}); "
            f"retrying in {sleep_s:g}s ({remaining / 60:.1f}m budget left)...",
            flush=True,
        )
        time.sleep(sleep_s)


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Submit a training + eval run to a Google Colab GPU via colab-cli."
    )
    parser.add_argument(
        "--gpu",
        default="L4",
        choices=SUPPORTED_GPUS,
        help="Colab GPU accelerator to allocate (default: L4).",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Colab session name (default: so101-<gpu>).",
    )
    parser.add_argument(
        "--reuse-session",
        action="store_true",
        help="Reuse an already-running Colab session instead of provisioning a new one.",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Leave the Colab VM running after the job finishes (burns compute units while idle).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output folder name under outputs/policies/ (default: colab-<gpu>-<timestamp>).",
    )
    parser.add_argument(
        "--revision",
        default="HEAD",
        help="Published Git revision on origin to check out on Colab (default: HEAD).",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip src.eval after training.",
    )
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=0.0,
        help="Seconds to wait without output from colab exec (0 = no limit, default: 0).",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=60.0,
        help="Seconds to sleep between retries on HTTP 503 or Allocation refused (0 = fail fast, default: 60).",
    )
    parser.add_argument(
        "--alloc-timeout",
        type=float,
        default=3000.0,
        help="Wall-clock seconds to keep retrying GPU allocation (0 = fail fast, default: 3000 = 50 min).",
    )
    args, train_args = parser.parse_known_args(argv)
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]
    return args, train_args


def repo_root() -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    return Path(out)


def public_https_url(remote_url: str) -> str:
    """Convert an SSH or HTTPS GitHub remote URL into a public HTTPS clone URL."""
    url = remote_url.strip()
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.removeprefix("git@github.com:")
    elif url.startswith("ssh://git@github.com/"):
        url = "https://github.com/" + url.removeprefix("ssh://git@github.com/")
    if not url.startswith("https://"):
        raise ValueError(f"Unsupported origin URL for unauthenticated Colab clone: {remote_url!r}")
    if not url.endswith(".git"):
        url += ".git"
    return url


def resolve_published_revision(root: Path, revision: str) -> tuple[str, str]:
    """Return ``(https_repo_url, full_sha)`` after verifying ``revision`` is on ``origin``."""
    rev_sha = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--verify", f"{revision}^{{commit}}"],
        text=True,
    ).strip()
    head_sha = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()

    if rev_sha == head_sha:
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
        if dirty:
            raise RuntimeError(
                "Working tree has uncommitted changes to tracked files. "
                "Commit and push them first, or pass --revision for a published commit."
            )

    origin_refs = subprocess.check_output(
        ["git", "-C", str(root), "branch", "-r", "--contains", rev_sha, "--list", "origin/*"],
        text=True,
    ).strip()
    if not origin_refs:
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        raise RuntimeError(
            f"Commit {rev_sha[:12]} is not present on any origin/* branch. "
            f"Push it first (e.g. `git push -u origin {branch}`) before submitting to Colab."
        )

    origin_url = subprocess.check_output(
        ["git", "-C", str(root), "remote", "get-url", "origin"], text=True
    ).strip()
    return public_https_url(origin_url), rev_sha


def local_wandb_api_key() -> str | None:
    """Return a local W&B API key from WANDB_API_KEY or ~/.netrc, if present."""
    if os.environ.get("WANDB_MODE") == "disabled":
        return None
    env_key = os.environ.get("WANDB_API_KEY", "").strip()
    if env_key:
        return env_key
    netrc_path = Path.home() / ".netrc"
    if not netrc_path.is_file():
        return None
    parsed = netrc.netrc(str(netrc_path))
    for host in WANDB_NETRC_HOSTS:
        auth = parsed.authenticators(host)
        if auth and auth[2]:
            return auth[2]
    return None


def extract_run_archive(archive: Path, dest: Path) -> None:
    """Extract a Colab run tarball, skipping W&B internal dirs and symlinks."""
    with tarfile.open(archive, "r:gz") as tf:
        members = [
            member
            for member in tf.getmembers()
            if "wandb" not in Path(member.name).parts[1:]
            and not member.issym()
            and not member.islnk()
        ]
        tf.extractall(dest, members=members, filter="data")


def run_on_session(
    session: str,
    *,
    root: Path,
    repo_url: str,
    revision: str,
    run_name: str,
    train_args: list[str],
    no_eval: bool = False,
    exec_timeout: float = 0.0,
) -> Path:
    """Execute one training (+ optional eval) job on an already-ready Colab session."""
    local_policies_dir = root / "outputs" / "policies"
    local_run_dir = local_policies_dir / run_name
    if local_run_dir.exists():
        raise FileExistsError(f"Local run directory already exists: {local_run_dir}")

    remote_script = root / "colab" / "remote_run.py"
    if not remote_script.is_file():
        raise FileNotFoundError(f"Missing remote runner: {remote_script}")

    wandb_key = local_wandb_api_key()
    wandb_mode = "online" if wandb_key else "disabled"
    if not wandb_key and os.environ.get("WANDB_MODE") != "disabled":
        print(
            "[colab-submit] No local W&B key found (set WANDB_API_KEY or run `wandb login`); "
            "running with WANDB_MODE=disabled.",
            flush=True,
        )

    with tempfile.TemporaryDirectory(prefix="so101-colab-") as tmp:
        tmp_dir = Path(tmp)
        out_tar = tmp_dir / "run_output.tar.gz"

        if wandb_key:
            netrc_file = tmp_dir / "wandb.netrc"
            netrc_file.write_text(
                "".join(
                    f"machine {host}\n  login user\n  password {wandb_key}\n"
                    for host in WANDB_NETRC_HOSTS
                ),
                encoding="utf-8",
            )
            os.chmod(netrc_file, 0o600)
            run_checked(
                ["colab", "upload", "-s", session, str(netrc_file), "/content/.wandb.netrc"]
            )

        run_checked(
            [
                "colab",
                "exec",
                "-s",
                session,
                "--timeout",
                str(exec_timeout),
                "--env",
                f"SO101_REPO_URL={repo_url}",
                "--env",
                f"SO101_REVISION={revision}",
                "--env",
                f"SO101_RUN_NAME={run_name}",
                "--env",
                f"SO101_TRAIN_ARGS_JSON={json.dumps(train_args)}",
                "--env",
                f"SO101_SKIP_EVAL={'1' if no_eval else '0'}",
                "--env",
                f"SO101_WANDB_MODE={wandb_mode}",
                "-f",
                str(remote_script),
            ]
        )
        run_checked(
            ["colab", "download", "-s", session, "/content/run_output.tar.gz", str(out_tar)]
        )

        local_policies_dir.mkdir(parents=True, exist_ok=True)
        extract_run_archive(out_tar, local_policies_dir)

    print(f"[colab-submit] Results downloaded to {local_run_dir}", flush=True)
    return local_run_dir


def main(argv: list[str] | None = None) -> None:
    args, train_args = parse_args(sys.argv[1:] if argv is None else argv)

    if shutil.which("colab") is None:
        raise RuntimeError(
            "`colab` CLI not found on PATH. Install with: uv tool install google-colab-cli"
        )

    root = repo_root()
    repo_url, revision = resolve_published_revision(root, args.revision)

    gpu_slug = args.gpu.lower()
    session = args.session or f"so101-{gpu_slug}"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"colab-{gpu_slug}-{timestamp}"

    local_run_dir = root / "outputs" / "policies" / run_name
    if local_run_dir.exists():
        raise FileExistsError(f"Local run directory already exists: {local_run_dir}")

    print(f"[colab-submit] Target {revision[:12]} from {repo_url}", flush=True)

    created_session = False
    try:
        if not args.reuse_session:
            allocate_session(
                session,
                args.gpu,
                retry_wait=args.retry_wait,
                alloc_timeout=args.alloc_timeout,
            )
            created_session = True

        run_on_session(
            session,
            root=root,
            repo_url=repo_url,
            revision=revision,
            run_name=run_name,
            train_args=train_args,
            no_eval=args.no_eval,
            exec_timeout=args.exec_timeout,
        )
    finally:
        if not args.keep and (created_session or args.reuse_session):
            print(f"[colab-submit] Stopping Colab session '{session}'...", flush=True)
            subprocess.run(["colab", "stop", "-s", session], check=False)

    run_checked(["colab", "usage"])


if __name__ == "__main__":
    main()
