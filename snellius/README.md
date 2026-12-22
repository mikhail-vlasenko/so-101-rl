# Lift training on Snellius

See the [shell and GPU budget guide](controller.md) for the agent workflow.
Track requested jobs separately from open-ended sweep budgets and record
Slurm usage on the desktop.

See [A100 wrist benchmarks](a100.md) for measured training speeds, memory,
camera settings and reproduction commands.

Use a dedicated clone on the login node. The public GitHub remote needs no
GitHub credentials on the cluster. Push changes from the desktop and keep
policies and logs under the ignored `outputs/policies/` directory.

## Once per login session

From a local terminal such as Ghostty, use a separate tmux server for
the interactive gateway. Replace USER with your SURF login.

```bash
tmux -L so101-snellius -f /dev/null new-session -s snellius ssh -o ForwardAgent=no -o ServerAliveInterval=60 USER@doornode.surfsara.nl
```

Sign in yourself, select Snellius and finish authentication before letting
an agent use the shell. Reserve that pane for the agent to avoid interleaved
commands. From the local checkout in `mujoco_env`, use
`python -m snellius shell 'squeue --me'` for one command or
`python -m snellius shell` for a sequence of commands. Press Ctrl+D to
leave the client. The pane stays signed in.
Use a separate terminal for your own work. The shell has your account's
permissions. To end access, run this locally from another terminal:

```bash
tmux -L so101-snellius kill-session -t snellius
```

Closing a terminal can leave tmux running. Submitted Slurm jobs survive
logout. Use `scancel JOBID` on Snellius to cancel a specific job.

Write and test scripts locally, including one-offs. Commit and push them
from the desktop. Run the published scripts on Snellius with short arguments
or a committed config. Use Open OnDemand Files for checkpoints and results.

## Automatic terminal recovery on the desktop

The optional systemd user timer checks every ten seconds during a graphical
session. If the dedicated `snellius` session has exactly one live SSH pane and
no attached client, it opens a Ghostty window with close confirmation enabled.
It only reattaches to the existing session. It cannot restore a lost SSH
connection, sign in, or submit a job.

Install once from the local checkout on the Omarchy desktop with the default
tmux socket directory and Ghostty installed.

```bash
install -Dm644 -t ~/.config/systemd/user snellius/desktop/so101-snellius-viewer.{service,timer}
systemctl --user daemon-reload
systemctl --user enable --now so101-snellius-viewer.timer
```

To leave the terminal closed, run `systemctl --user disable --now so101-snellius-viewer.timer`
before closing the window. To end cluster access, end the tmux session as
described above. Recovery stays idle until you start a new session yourself.

## Once per installation

From the Snellius home directory:

```bash
git clone https://github.com/mikhail-vlasenko/so-101-rl.git
cd so-101-rl
sinfo -s
bash -l snellius/setup.sh
```

This creates a dedicated Python 3.12 environment for MuJoCo Warp, TorchRL and CUDA
PyTorch. It needs pip download access during installation.
Check the modules with `module spider Python` if setup fails. Keep this
environment fixed while jobs are queued or running.

For an existing wrist environment, run the setup script again before submitting
TorchRL training jobs. The learner versions are pinned in
`requirements/torchrl.txt`.

## Submit an experiment

Run in ~/so-101-rl on Snellius. Check the allocation and wall time before
spending GPU budget. To validate a request without submitting:

```bash
git pull --ff-only
sbatch --test-only snellius/train.sbatch "$(git rev-parse HEAD)" lift.updates=2
```

The submit helper pulls the latest changes and passes the exact commit to Slurm.
The job checks out that revision in a fresh temporary directory on the
compute node. Leave the login clone in place. Pass absolute paths to any
previous weights, including `lift.init_checkpoint` and `lift.init_decoder`. The trainer
creates a fresh optimizer. Allow time for Warp compilation and evaluation.

```bash
bash snellius/submit.sh lift.updates=2
squeue -u "$USER"
tail -40 slurm-JOBID.log
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode
```

The default request is one full A100 on `gpu_a100` for up to 20 minutes.
Keep this partition unless the user explicitly requests an H100. To
allow an hour on the A100, use
`SBATCH_TIMELIMIT=01:00:00 bash snellius/submit.sh lift.seconds=1800`.
Set SBATCH_ACCOUNT if required by the allocation. Each job runs training and
then evaluates final.pt using policy actions only. Two PPO updates check the pipeline only.
For a [staged lift run](../training.md#gradual-lift-curriculum),
pass `lift.seconds=900` to the same job. Allow extra
allocation time for startup and final evaluation.

For the [sponge machine](../training.md#sponge-machine), pass
`--machine-from JOBID` followed by overrides. Use a staged GRU lift
parent with a segmentation decoder. The job starts with deposit practice,
logs each curriculum transition and evaluates the last trained stage.
Use `--single-tray-from JOBID` for the one-drawer practice recipe. Resume
the two-drawer task with `--machine-from JOBID lift.machine.stage=rule`.
To compare a promotion checkpoint and a later policy on the same starts,
pass `--machine-eval STAGE SEED JOB CHECKPOINT [JOB CHECKPOINT ...]`.
Repeat the job ID for two checkpoints of one run. This writes each parent’s
evaluations under the new job directory without modifying training runs.
Allow time for mean and sampled trials, plus a trial with memory cleared
at acceptance once the policy trains complete transfers.

For [drawer retrieval](../training.md#drawer-retrieval) pass `recipe=drawer`
or `--drawer-from JOBID` followed by overrides. The latter initializes the
policy and segmentation decoder from the named run with a fresh optimizer.
Match the parent memory and spread architecture. Use `lift.drawer.experiment`
for a short method label. Filter W&B runs by task, experiment, parent job,
spread, correlation, seed and Slurm ID. Budget for mean and sampled trials
under both configured and nominal desk appearance.

For observation-only exploration use `--curious-from JOBID` with a
global-spread GRU and `lift.drawer.curiosity.method=rnd` (or another
visual method). It needs only the policy checkpoint, skips importing the
lift value function and does not load a segmentation decoder. Use
`recipe=curious` for the corresponding scratch run.

Use `--drawer-visual-from JOBID` with a global-spread lift GRU for the
[episodic drawer recipe](../research/visual_results.md). This transfers the
policy and privileged critic. Its four-channel segmentation decoder starts
fresh because the lift decoder only predicts two channels.

For a separate matched evaluation pass `--drawer-audit SEED WORLDS JOBID ...`.
This reads the initial, 15-minute, 30-minute and final policies available
from each run. It uses the original closed drawer for 20 seconds, checks
the initial wrist frames and poses match, and reports paired changes against
the first initial policy. Search the Slurm log for `DRAWER` for the scores.
Use `--drawer-solver` with the same arguments to check the 15-minute and
final policies with both solver iteration limits quadrupled. Compare the
start fingerprints before interpreting changes in success and solver flags.
Use `--drawer-curve` for early acquisition. It adds the last checkpoints
saved within five and ten minutes of training to the 15-minute and final
comparison, including the initial policy. Use runs of at least five minutes.

Pass `lift.run_name=low-lr` or another short variant label with the training
overrides. Keep the Slurm reservation token as the job name.
See [comparing tasks](../training.md#comparing-tasks-in-wb) for metric definitions.
Non-test jobs stream flushed PPO updates to the configured W&B project
under `wrist-snellius-JOBID`. The output folder contains `wandb-url.txt`.
The logger uses the interpreter from `~/.local/bin/wandb` or the explicit path
in `WRIST_WANDB_PYTHON`. Sign in with that environment on the login node.
Runs with at most two requested updates skip logging. Set `WANDB_MODE=disabled`
to skip it for longer jobs. The trainer and evaluator keep writing local files
even if W&B is unreachable.

To backfill a finished job in the current format from the login checkout,
run the following with the W&B interpreter. It resumes the same run ID and
skips uploaded updates.

```bash
env -u PYTHONNOUSERSITE /usr/bin/python3 -m snellius.log_wandb outputs/policies/snellius-JOBID
```

The older Anaconda path in the W&B shebang may be missing on H100
nodes. The batch script also checks system Python for the user package.
For a completed desktop run use `python -m snellius.log_wandb --local
--revision REVISION outputs/policies/UNIQUE-NAME` in the desktop environment.

### Paired lift experiments

Put the experiment flag first. The default without a flag still runs
`src.eval`. The following examples use the [GRU with motor and payload DR](../training.md#fitted-arm-runs-and-paired-evaluation)
and reserve extra time for setup and evaluation. Replace job IDs with your
own. Run these commands separately.

```bash
# From scratch, with nominal, target and sampled lift counts.
SBATCH_TIMELIMIT=00:38:00 bash snellius/submit.sh --audit recipe=staged_drive \
  lift.seconds=1800 lift.seed=31951 lift.eval_seed=918731
# Train a variant and also score the saved reference on the same starts.
SBATCH_TIMELIMIT=00:38:00 bash snellius/submit.sh --reference-job 30749280 \
  recipe=staged_drive lift.ppo.adaptive_spread=false lift.seconds=1800 \
  lift.seed=31951 lift.eval_seed=918731
# Continue the fitted B run at full DR and compare with its parent.
SBATCH_TIMELIMIT=01:08:00 bash snellius/submit.sh --continue-job 30749280 \
  lift.seconds=3600 lift.seed=31952 lift.eval_seed=918731
# Evaluation only, with the first job's simulator and the second as reference.
bash snellius/submit.sh --compare 30749280 30749111
```

Job IDs resolve under `outputs/policies` first and `outputs/wrist` second.
Comparison-only jobs copy the candidate config and initial and final weights
to a new run directory. They leave both sources untouched and skip PPO and
W&B. Training jobs publish reference metrics alongside the candidate's scores.

### Warp kernel cache

To diagnose a failed replay in isolation, put `--fresh-cache` immediately
after the commit argument and before `--drawer-solver`. This compiles in the
job's private temporary directory. Allow time for cold compilation. The
job removes both temporary caches on exit and leaves shared caches alone.

After a node failure, a cached Warp kernel may be corrupt. If the next job
reports CUDA error 200 and a cached PTX file starts with zero bytes, retry
with fresh cache directories. Keep the old directories intact for other jobs.
Set the paths **inside** the batch script before Python starts. Variables
set on the login node may not reach the allocation.

```bash
export WARP_CACHE_PATH="$HOME/.cache/so101-warp-fresh"
export CUDA_CACHE_PATH="$HOME/.cache/so101-cuda-fresh"
```

Check the `Kernel cache` line in the log and reuse the working paths for
subsequent jobs to avoid paying for compilation again.
For throughput comparisons, use the same observation and PPO settings and
measure the change in `steps` divided by the change in `seconds` from update
2 to the final update in `train.jsonl`. This includes resets, rendering,
simulation and optimization. Report startup separately.

## Compare runs and retrieve a policy

```bash
run=outputs/policies/snellius-JOBID
cat "$run"/commit.txt
tail -1 "$run"/train.jsonl
cat "$run"/eval*/metrics.json
```

Keep these results on the cluster for follow-up jobs. Use Open OnDemand
Files to download selected final.pt, config.yaml and train.jsonl into a fresh
local outputs/policies/snellius-JOBID directory. Retain the evaluation folder
for replay and segmentation.pt for decoder fine-tuning when present.
With direct SSH access, the whole run can instead be retrieved from the desktop:

```bash
rsync -av USER@snellius.surf.nl:so-101-rl/outputs/policies/snellius-JOBID outputs/policies/
```
