# Wrist training on Snellius

Use the [Doornode controller](controller.md) for shared budgets, sweeps,
job tracking and small result downloads.

See [A100 wrist benchmarks](a100.md) for measured training speeds, memory,
camera settings and reproduction commands.

Use a dedicated clone on the login node. The public GitHub remote needs no
GitHub credentials on the cluster. Push changes from the desktop and keep
policies and logs under the ignored `outputs/wrist/` directory.

## Once per login session

From a local terminal such as Ghostty, use a separate tmux server for
the interactive gateway. Replace USER with your SURF login.

```bash
tmux -L so101-snellius -f /dev/null new-session -s snellius ssh -o ForwardAgent=no -o ServerAliveInterval=60 USER@doornode.surfsara.nl
```

Sign in yourself, select Snellius and finish authentication before letting
an agent use the shell. Reserve that pane for the agent to avoid interleaved
commands. The agent can inspect the shell with
`tmux -L so101-snellius capture-pane -pt snellius` and use
`tmux -L so101-snellius send-keys -t snellius -l 'command'` followed by
`tmux -L so101-snellius send-keys -t snellius Enter`.
Use a separate terminal for your own work. The shell has your account's
permissions. To end access, run this locally from another terminal:

```bash
tmux -L so101-snellius kill-session -t snellius
```

Closing a terminal can leave tmux running. Submitted Slurm jobs survive
logout. Use `scancel JOBID` on Snellius to cancel a specific job.

Write experiment scripts locally. Transfer one-off files with SFTP or
Open OnDemand Files when available, or use the Git workflow above for
shared scripts. Keep terminal commands short. An authenticated interactive
gateway shell alone does not provide an SFTP connection.

## Once per installation

From the Snellius home directory:

```bash
git clone https://github.com/mikhail-vlasenko/so-101-rl.git
cd so-101-rl
sinfo -s
bash -l snellius/setup.sh
```

This creates a dedicated Python 3.12 environment for MuJoCo Warp, TorchRL and CUDA
PyTorch, separate from SB3. It needs pip download access during installation.
Check the modules with `module spider Python` if setup fails. Keep this
environment fixed while jobs are queued or running.

For an existing wrist environment, run the setup script again before submitting
TorchRL training jobs. The learner versions are pinned in
`research/torchrl-requirements.txt`.

## Submit an experiment

Run in ~/so-101-rl on Snellius. Check the allocation and wall time before
spending GPU budget. To validate a request without submitting:

```bash
git pull --ff-only
sbatch --test-only snellius/wrist.sbatch "$(git rev-parse HEAD)" wrist.updates=2
```

The submit helper pulls the latest changes and passes the exact commit to Slurm.
The job checks out that revision in a fresh temporary directory on the
compute node. Leave the login clone in place. Pass absolute paths to any
previous weights, including --init and wrist.init_decoder. The trainer
creates a fresh optimizer. Allow time for Warp compilation and evaluation.

```bash
bash snellius/submit.sh wrist.updates=2
squeue -u "$USER"
tail -40 slurm-JOBID.log
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode
```

The default request is one A100 for up to 20 minutes. To override resources
use Slurm environment variables, for example
`SBATCH_PARTITION=gpu_h100 SBATCH_TIMELIMIT=01:00:00 bash snellius/submit.sh wrist.seconds=1800`.
Set SBATCH_ACCOUNT if required by the allocation. Each job runs training and
then evaluates final.pt without scripted recovery. Recurrent runs with a
training deadline, latency and observation noise use matched mean-action
and sampled rollouts through the deadline. Other jobs use the full
policy-only lift evaluation. Two PPO updates check the pipeline only.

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
run=outputs/wrist/snellius-JOBID
cat "$run"/commit.txt
tail -1 "$run"/train.jsonl
cat "$run"/eval*/metrics.json
```

Keep these results on the cluster for follow-up jobs. Use Open OnDemand
Files to download selected final.pt, config.yaml and train.jsonl into a fresh
local outputs/wrist/snellius-JOBID directory. Retain the evaluation folder
for replay and segmentation.pt for decoder fine-tuning when present.
With direct SSH access, the whole run can instead be retrieved from the desktop:

```bash
rsync -av USER@snellius.surf.nl:so-101-rl/outputs/wrist/snellius-JOBID outputs/wrist/
```
