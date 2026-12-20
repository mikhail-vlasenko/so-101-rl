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
test "$4" = src.train && mkdir -p "$6"
if test "$4" = research.drawer_audit; then
    test -d "$WARP_CACHE_PATH" && test -d "$CUDA_CACHE_PATH"
    test "$WARP_CACHE_PATH" != "$CUDA_CACHE_PATH"
    mkdir -p "$6"
    printf '%s\\n' "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" > "$6/caches"
fi
printf '%s\\n' "$@" >> "$6/steps"
""",
    }.items():
        executable = commands / name
        executable.write_text("#!/bin/bash\n" + script + "\n")
        executable.chmod(0o755)
    activate = tmp_path / ".venvs/so101-wrist-42/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.touch()
    env = dict(os.environ, WANDB_MODE="disabled", HOME=str(tmp_path), TMPDIR=str(tmp_path),
               PATH=f"{commands}:{os.environ['PATH']}", SLURM_SUBMIT_DIR=str(repo),
               SLURM_JOB_ID="42")
    subprocess.run(["bash", "snellius/submit.sh", "lift.updates=2"], cwd=repo, env=env, check=True)
    queued = (repo / "queued").read_text().splitlines()
    assert queued == ["snellius/train.sbatch", revision, "lift.updates=2"]
    (upstream / "version").write_text("newer")
    git("commit", "-qam", "newer")
    subprocess.run(["git", "pull", "--ff-only"], cwd=repo, check=True)
    subprocess.run(["bash", *queued], cwd=repo, env=env, check=True)
    run = repo / "outputs/policies/snellius-42"
    assert (run / "commit.txt").read_text().strip() == revision
    assert (run / "steps").read_text().splitlines() == [
        "python", "-u", "-m", "src.train", "--run", str(run), "lift.updates=2",
        "python", "-u", "-m", "src.eval", "--run", str(run),
        "--checkpoint", "final.pt", "--lift", "policy",
    ]
    assert (repo / "version").read_text() == "newer"
    assert not list(tmp_path.glob("so101-42.*"))

    for name in ("config.yaml", "initial.pt", "final.pt"):
        (run/name).write_text(name)
    control = repo / "outputs/wrist/snellius-41"
    control.mkdir(parents=True)
    for name in ("config.yaml", "final.pt", "segmentation.pt"):
        (control/name).touch()
    compare = ["bash", queued[0], revision, "--compare"]
    env["SLURM_JOB_ID"] = "43"
    for ids in (["42"], ["42", "../41"], ["42", "99"]):
        assert subprocess.run([*compare, *ids], cwd=repo, env=env).returncode != 0
    subprocess.run([*compare, "42", "41"], cwd=repo, env=env, check=True)
    pair = repo / "outputs/policies/snellius-43"
    reference = ["--reference", str(control/"final.pt")]
    assert (pair/"steps").read_text().splitlines() == [
        "python", "-u", "-m", "src.lift_replay", "--run", str(pair), *reference,
    ]
    assert (pair/"paired-jobs.txt").read_text().splitlines() == ["42", "41"]
    assert (pair/"final.pt").read_text() == "final.pt"

    env["SLURM_JOB_ID"] = "52"
    subprocess.run(["bash", queued[0], revision, "--fresh-cache", "--drawer-solver",
                    "823173", "1024", "42"], cwd=repo, env=env, check=True)
    audit = repo/"outputs/policies/snellius-52"
    assert (audit/"steps").read_text().splitlines() == [
        "python", "-u", "-m", "research.drawer_audit", "--out", str(audit),
        "--seed", "823173", "--worlds", "1024", "--solver-factor", "4", "--seconds", "900", str(run)]
    for cache in (audit/"caches").read_text().splitlines():
        assert Path(cache).parent.parent == tmp_path and not Path(cache).exists()

    for job, flags, recipe, replay in (
        ("44", ["--audit", "recipe=staged_drive"], ["recipe=staged_drive"], False),
        ("45", ["--reference-job", "41", "recipe=staged"], ["recipe=staged"], True),
        ("46", ["--continue-job", "41"],
         ["recipe=continue_drive", "lift.parent_job=41", f'lift.parent_run="{control}"'], True),
    ):
        env["SLURM_JOB_ID"] = job
        subprocess.run(["bash", queued[0], revision, *flags, "lift.seed=123"],
                       cwd=repo, env=env, check=True)
        dest = repo/f"outputs/policies/snellius-{job}"
        steps = (dest/"steps").read_text().splitlines()
        assert steps.index("src.train") < steps.index("src.lift_replay")
        assert set(recipe + ["lift.seed=123"]) <= set(steps)
        assert ("--reference" in steps) == replay
        if replay:
            assert steps[steps.index("--reference")+1] == str(control/"final.pt")

    for job, task, recipe in (("47", "machine", "sponge_machine"),
                              ("51", "single-tray", "single_tray"),
                              ("53", "drawer-visual", "drawer_visual"),
                              ("48", "curious", "curious"), ("49", "drawer", "drawer")):
        env["SLURM_JOB_ID"] = job
        subprocess.run(["bash", queued[0], revision, f"--{task}-from", "41", "lift.seed=123"],
                       cwd=repo, env=env, check=True)
        steps = (repo/f"outputs/policies/snellius-{job}/steps").read_text().splitlines()
        assert steps.index("src.train") < steps.index("src.eval")
        assert {f"recipe={recipe}", "+lift.parent_job=41", f'lift.init_checkpoint="{control}/final.pt"',
                "lift.seed=123", "final.pt", "policy"} <= set(steps)
        assert (f'lift.init_decoder="{control}/segmentation.pt"' in steps) == (task not in ("curious", "drawer-visual"))

    env["SLURM_JOB_ID"] = "50"
    (run/"train.jsonl").touch()
    (run/"step8.pt").touch()
    subprocess.run(["bash", queued[0], revision, "--machine-eval", "deposit", "987",
                    "42", "step8.pt", "42", "final.pt"], cwd=repo, env=env, check=True)
    dest = repo/"outputs/policies/snellius-50/42"
    assert (dest/"steps").read_text().splitlines() == [
        arg for checkpoint in ("step8.pt", "final.pt")
        for arg in ("python", "-u", "-m", "src.eval", "--run", str(dest),
                    "--checkpoint", checkpoint, "lift.machine.stage=deposit", "lift.eval_seed=987")]
    assert (dest/"step8.pt").exists() and (dest/"train.jsonl").exists()
    assert (dest/"final.pt").read_text() == (run/"final.pt").read_text()
