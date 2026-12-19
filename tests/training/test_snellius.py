"""Simulate queue delay and GPU job steps with local Git and stubbed Slurm."""

import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def test_submit_pins_source_and_evaluates_final(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    shutil.copytree(ROOT / "snellius", upstream / "snellius")

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=upstream, text=True).strip()

    git("init", "-q")
    git("add", "snellius")
    git("commit", "-qm", "setup")
    repo = tmp_path / "login"
    git("clone", "-q", str(upstream), str(repo))
    (upstream / "version").write_text("submitted")
    git("add", "version")
    git("commit", "-qm", "experiment")
    revision = git("rev-parse", "HEAD")

    commands = tmp_path / "bin"
    commands.mkdir()
    for name, script in {
        "module": "exit 0",
        "nvidia-smi": "exit 0",
        "sbatch": 'printf "%s\\n" "$@" > queued',
        "srun": """
set -eu
test "$(cat version)" = submitted
test "$4" = research.train_wrist && mkdir -p "$6"
printf '%s\\n' "$@" >> "$6/steps"
""",
    }.items():
        executable = commands / name
        executable.write_text("#!/bin/bash\n" + script + "\n")
        executable.chmod(0o755)
    activate = tmp_path / ".venvs/so101-wrist-42/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.touch()
    env = dict(os.environ, HOME=str(tmp_path), TMPDIR=str(tmp_path),
               PATH=f"{commands}:{os.environ['PATH']}", SLURM_SUBMIT_DIR=str(repo),
               SLURM_JOB_ID="42")
    subprocess.run(["bash", "snellius/submit.sh", "wrist.updates=2"], cwd=repo, env=env, check=True)
    queued = (repo / "queued").read_text().splitlines()
    assert queued == ["snellius/wrist.sbatch", revision, "wrist.updates=2"]
    (upstream / "version").write_text("newer")
    git("commit", "-qam", "newer")
    subprocess.run(["git", "pull", "--ff-only"], cwd=repo, check=True)
    subprocess.run(["bash", *queued], cwd=repo, env=env, check=True)
    run = repo / "outputs/wrist/snellius-42"
    assert (run / "commit.txt").read_text().strip() == revision
    assert (run / "steps").read_text().splitlines() == [
        "python", "-u", "-m", "research.train_wrist", "--run", str(run), "wrist.updates=2",
        "python", "-u", "-m", "research.wrist_replay", "--run", str(run),
    ]
    assert (repo / "version").read_text() == "newer"
    assert not list(tmp_path.glob("so101-42.*"))
    for name in ("config.yaml", "initial.pt", "final.pt"):
        (run/name).write_text(name)
    control = repo / "outputs/wrist/snellius-41"
    control.mkdir()
    (control/"final.pt").touch()
    env["SLURM_JOB_ID"] = "43"
    subprocess.run(["bash", queued[0], revision, "--compare", "42", "41"],
                   cwd=repo, env=env, check=True)
    pair = repo / "outputs/wrist/snellius-43"
    assert (pair/"steps").read_text().splitlines() == [
        "python", "-u", "-m", "research.wrist_replay", "--run", str(pair),
        "--reference", str(control/"final.pt"),
    ]
    assert (pair/"paired-jobs.txt").read_text().splitlines() == ["42", "41"]
    assert (pair/"final.pt").read_text() == "final.pt"
