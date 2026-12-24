#!/usr/bin/env python3
"""Run an SO-101 Warp/TorchRL training job on a Google Colab GPU via ``colab`` CLI.

Packages a local Git revision (including unpushed branch commits), uploads it to
a Colab GPU runtime, provisions the pinned Python 3.12 environment, executes
``src.train`` (and ``src.eval`` unless ``--no-eval`` is passed), downloads the
run directory into ``outputs/policies/<run_name>``, and stops the VM unless
``--keep`` is requested.

Usage:
    python3 colab/submit.py --gpu L4 -- lift.updates=10
    python3 colab/submit.py --gpu A100 --run-name colab-staged-s1 -- lift.seconds=600
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


SUPPORTED_GPUS = ("T4", "L4", "G4", "A100", "H100")


def run_checked(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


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
        help="Git revision to archive and run (default: HEAD).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Package the current working tree (tracked files + colab/) instead of a clean git archive.",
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
    args, train_args = parser.parse_known_args(argv)
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]
    return args, train_args


def repo_root() -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    return Path(out)


def build_archive(root: Path, revision: str, allow_dirty: bool, dest: Path) -> str:
    rev_sha = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", revision], text=True
    ).strip()

    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty and not allow_dirty:
        raise RuntimeError(
            "Working tree has uncommitted changes to tracked files. "
            "Commit them first or pass --allow-dirty."
        )

    if not allow_dirty:
        run_checked(
            ["git", "-C", str(root), "archive", "--format=tar.gz", "-o", str(dest), rev_sha]
        )
        return rev_sha

    files = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).split("\0")
    with tarfile.open(dest, "w:gz") as tf:
        for rel in files:
            if not rel:
                continue
            full = root / rel
            if full.is_file() or full.is_symlink():
                tf.add(full, arcname=rel)
    return f"{rev_sha}-dirty"


def main(argv: list[str] | None = None) -> None:
    args, train_args = parse_args(sys.argv[1:] if argv is None else argv)

    if shutil.which("colab") is None:
        raise RuntimeError(
            "`colab` CLI not found on PATH. Install with: uv tool install google-colab-cli"
        )

    root = repo_root()
    gpu_slug = args.gpu.lower()
    session = args.session or f"so101-{gpu_slug}"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"colab-{gpu_slug}-{timestamp}"

    local_policies_dir = root / "outputs" / "policies"
    local_run_dir = local_policies_dir / run_name
    if local_run_dir.exists():
        raise FileExistsError(f"Local run directory already exists: {local_run_dir}")

    remote_script = root / "colab" / "remote_run.py"
    if not remote_script.is_file():
        raise FileNotFoundError(f"Missing remote runner: {remote_script}")

    created_session = False
    with tempfile.TemporaryDirectory(prefix="so101-colab-") as tmp:
        tmp_dir = Path(tmp)
        repo_tar = tmp_dir / "so-101-rl.tar.gz"
        out_tar = tmp_dir / "run_output.tar.gz"

        revision_label = build_archive(root, args.revision, args.allow_dirty, repo_tar)
        size_mb = repo_tar.stat().st_size / (1024 * 1024)
        print(f"[colab-submit] Packaged {revision_label} ({size_mb:.2f} MiB)", flush=True)

        try:
            if not args.reuse_session:
                run_checked(["colab", "new", "-s", session, "--gpu", args.gpu])
                created_session = True

            run_checked(
                ["colab", "upload", "-s", session, str(repo_tar), "/content/so-101-rl.tar.gz"]
            )
            run_checked(
                [
                    "colab",
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    str(args.exec_timeout),
                    "--env",
                    f"SO101_RUN_NAME={run_name}",
                    "--env",
                    f"SO101_REVISION={revision_label}",
                    "--env",
                    f"SO101_TRAIN_ARGS_JSON={json.dumps(train_args)}",
                    "--env",
                    f"SO101_SKIP_EVAL={'1' if args.no_eval else '0'}",
                    "-f",
                    str(remote_script),
                ]
            )
            run_checked(
                ["colab", "download", "-s", session, "/content/run_output.tar.gz", str(out_tar)]
            )
        finally:
            if not args.keep and (created_session or args.reuse_session):
                print(f"[colab-submit] Stopping Colab session '{session}'...", flush=True)
                subprocess.run(["colab", "stop", "-s", session], check=False)

        local_policies_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(local_policies_dir, filter="data")

    print(f"[colab-submit] Results downloaded to {local_run_dir}", flush=True)
    run_checked(["colab", "usage"])


if __name__ == "__main__":
    main()
