"""Remote entrypoint executed on the Colab VM via ``colab exec``.

Extracts the uploaded repository tarball, provisions the pinned Python 3.12
environment, runs ``src.train`` (and optionally ``src.eval``), and packages
the resulting run directory into ``/content/run_output.tar.gz`` for download.

Configuration is passed through environment variables set via ``colab exec --env``:
  SO101_RUN_NAME: Name of the run folder under ``/content/runs``.
  SO101_REVISION: Git commit SHA being executed.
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


REPO_ARCHIVE = Path("/content/so-101-rl.tar.gz")
REPO_DIR = Path("/content/so-101-rl")
VENV_DIR = Path(os.environ.get("SO101_COLAB_VENV", "/content/.venvs/so101-wrist-42"))
CACHE_ROOT = Path("/content/.cache")
OUTPUT_ARCHIVE = Path("/content/run_output.tar.gz")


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


def main() -> None:
    run_name = os.environ["SO101_RUN_NAME"]
    revision = os.environ["SO101_REVISION"]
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

    if not REPO_ARCHIVE.is_file():
        raise FileNotFoundError(f"Missing uploaded repo archive: {REPO_ARCHIVE}")

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REPO_ARCHIVE, "r:gz") as tf:
        tf.extractall(REPO_DIR, filter="data")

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
    train_env["PATH"] = f"{VENV_DIR / 'bin'}:{train_env.get('PATH', '')}"

    run_dir = Path("/content/runs") / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)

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

    if OUTPUT_ARCHIVE.exists():
        OUTPUT_ARCHIVE.unlink()
    with tarfile.open(OUTPUT_ARCHIVE, "w:gz") as tf:
        tf.add(run_dir, arcname=run_name)

    total_seconds = time.monotonic() - t0
    size_mb = OUTPUT_ARCHIVE.stat().st_size / (1024 * 1024)
    print(
        f"[so101-colab] Packed {OUTPUT_ARCHIVE} ({size_mb:.2f} MiB) in {total_seconds:.1f}s total",
        flush=True,
    )


if __name__ == "__main__":
    main()
