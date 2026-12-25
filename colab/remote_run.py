"""Remote entrypoint executed on the Colab VM via ``colab exec``.

Clones or fetches the public repository into ``/content/so-101-rl``, checks out
the exact Git commit SHA, provisions the pinned Python 3.12 environment, runs
``src.train`` (and optionally ``src.eval``), and packages the resulting run
directory into ``/content/run_output.tar.gz`` for download.

Configuration is passed through environment variables set via ``colab exec --env``:
  SO101_REPO_URL: Public HTTPS clone URL for the repository.
  SO101_REVISION: Full 40-character Git commit SHA to check out.
  SO101_RUN_NAME: Name of the run folder under ``/content/runs``.
  SO101_TRAIN_ARGS_JSON: JSON list of Hydra overrides for ``src.train``.
  SO101_SKIP_EVAL: ``"1"`` to skip ``src.eval`` after training, ``"0"`` otherwise.
"""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time


REPO_DIR = Path("/content/so-101-rl")
VENV_DIR = Path(os.environ.get("SO101_COLAB_VENV", "/content/.venvs/so101-wrist-42"))
CACHE_ROOT = Path("/content/.cache")
OUTPUT_ARCHIVE = Path("/content/run_output.tar.gz")
STAGED_NETRC = Path("/content/.wandb.netrc")


def run_streaming(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    """Run a subprocess and stream combined output through Python stdout."""
    print(f"[so101-colab] $ {shlex.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Command exited with code {code}: {shlex.join(cmd)}")


def sync_repo(repo_url: str, revision: str, env: dict[str, str]) -> None:
    """Clone or fetch the repository and detach cleanly at ``revision``."""
    if not (REPO_DIR / ".git").is_dir():
        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        run_streaming(["git", "clone", repo_url, str(REPO_DIR)], cwd=Path("/content"), env=env)
    else:
        run_streaming(["git", "remote", "set-url", "origin", repo_url], cwd=REPO_DIR, env=env)
        run_streaming(["git", "fetch", "--prune", "origin"], cwd=REPO_DIR, env=env)

    run_streaming(["git", "checkout", "--force", "--detach", revision], cwd=REPO_DIR, env=env)
    run_streaming(["git", "clean", "-fdx"], cwd=REPO_DIR, env=env)

    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_DIR), env=env, text=True
    ).strip()
    if actual != revision:
        raise RuntimeError(f"Checked out {actual}, expected {revision}")


def main() -> None:
    repo_url = os.environ["SO101_REPO_URL"]
    revision = os.environ["SO101_REVISION"]
    run_name = os.environ["SO101_RUN_NAME"]
    train_args: list[str] = json.loads(os.environ["SO101_TRAIN_ARGS_JSON"])
    skip_eval = os.environ["SO101_SKIP_EVAL"] == "1"

    t0 = time.monotonic()
    base_env = os.environ.copy()

    run_streaming(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv",
        ],
        cwd=Path("/content"),
        env=base_env,
    )

    sync_repo(repo_url, revision, base_env)

    setup_start = time.monotonic()
    run_streaming(["bash", "colab/setup.sh"], cwd=REPO_DIR, env=base_env)
    setup_seconds = time.monotonic() - setup_start
    print(f"[so101-colab] Setup finished in {setup_seconds:.1f}s", flush=True)

    venv_python = str(VENV_DIR / "bin" / "python")
    warp_cache = CACHE_ROOT / "so101-warp"
    cuda_cache = CACHE_ROOT / "so101-cuda"
    warp_cache.mkdir(parents=True, exist_ok=True)
    cuda_cache.mkdir(parents=True, exist_ok=True)

    train_env = base_env.copy()
    train_env.pop("PYTHONPATH", None)
    train_env["PYTHONNOUSERSITE"] = "1"
    train_env["OMP_NUM_THREADS"] = "1"
    train_env["OPENBLAS_NUM_THREADS"] = "1"
    train_env["WARP_CACHE_PATH"] = str(warp_cache)
    train_env["CUDA_CACHE_PATH"] = str(cuda_cache)
    train_env["SO101_COLAB"] = "1"
    train_env["SO101_REVISION"] = revision
    train_env["PATH"] = f"{VENV_DIR / 'bin'}:{train_env.get('PATH', '')}"

    wandb_mode = os.environ.get("SO101_WANDB_MODE", "online")
    home_netrc = Path.home() / ".netrc"
    installed_netrc = False
    if wandb_mode == "disabled":
        train_env["WANDB_MODE"] = "disabled"
    elif STAGED_NETRC.is_file():
        shutil.move(str(STAGED_NETRC), str(home_netrc))
        os.chmod(home_netrc, 0o600)
        installed_netrc = True

    run_dir = Path("/content/runs") / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        train_cmd = [venv_python, "-u", "-m", "src.train", "--run", str(run_dir), *train_args]
        train_start = time.monotonic()
        run_streaming(train_cmd, cwd=REPO_DIR, env=train_env)
        train_seconds = time.monotonic() - train_start
        print(f"[so101-colab] Training finished in {train_seconds:.1f}s", flush=True)

        (run_dir / "commit.txt").write_text(f"{revision}\n", encoding="utf-8")
        (run_dir / "command.sh").write_text(
            shlex.join(["python", "-m", "src.train", "--run", str(run_dir), *train_args])
            + "\n",
            encoding="utf-8",
        )
        packages = subprocess.check_output(
            [venv_python, "-m", "pip", "freeze"],
            cwd=str(REPO_DIR),
            env=train_env,
            text=True,
        )
        (run_dir / "packages.txt").write_text(packages, encoding="utf-8")

        if not skip_eval:
            eval_cmd = [
                venv_python,
                "-u",
                "-m",
                "src.eval",
                "--run",
                str(run_dir),
                "--checkpoint",
                "final.pt",
                "--lift",
                "policy",
            ]
            eval_start = time.monotonic()
            run_streaming(eval_cmd, cwd=REPO_DIR, env=train_env)
            eval_seconds = time.monotonic() - eval_start
            print(f"[so101-colab] Evaluation finished in {eval_seconds:.1f}s", flush=True)
    finally:
        if installed_netrc and home_netrc.exists():
            home_netrc.unlink()
        if STAGED_NETRC.exists():
            STAGED_NETRC.unlink()

    if OUTPUT_ARCHIVE.exists():
        OUTPUT_ARCHIVE.unlink()

    def _pack_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if "wandb" in Path(info.name).parts[1:] or info.issym() or info.islnk():
            return None
        return info

    with tarfile.open(OUTPUT_ARCHIVE, "w:gz") as tf:
        tf.add(run_dir, arcname=run_name, filter=_pack_filter)

    total_seconds = time.monotonic() - t0
    size_mb = OUTPUT_ARCHIVE.stat().st_size / (1024 * 1024)
    print(
        f"[so101-colab] Packed {OUTPUT_ARCHIVE} ({size_mb:.2f} MiB) in {total_seconds:.1f}s total",
        flush=True,
    )


if __name__ == "__main__":
    main()
