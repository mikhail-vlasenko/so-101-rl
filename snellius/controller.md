# Running experiments through Doornode

The local CLI talks to the authenticated tmux pane described in the
[login guide](README.md). Run from the repository root in `mujoco_env`.
Sign in yourself and reserve the single SSH pane for the shell bridge.
It expects the Snellius login prompt on intN with an empty ❯ line.
Manual commands in that pane bypass the pane lock.

## Use the shell

~~~bash
python -m snellius shell 'squeue --me'
python -m snellius shell 'cd ~/so-101-rl'
python -m snellius shell 'tail -n 40 slurm-30747556.log'
python -m snellius shell
~~~

With no argument, type one command per line. Ctrl+D leaves the local
client. Typing `exit` would end the remote shell. The same pane retains
its working directory and environment across calls. Quote commands locally
so variables and pipes reach the remote shell unchanged.

Each command appears verbatim in the SSH pane. The local client reads
the visible output up to the next prompt. Standard output and errors
appear together. The local exit code describes the bridge. Run `echo $?`
as the next command to see the last remote exit code.

Use short, noninteractive commands (one printable line up to 1024 bytes).
Use `head` or `tail` to fit output within 800 scrollback rows. Avoid pagers,
passwords, full-screen programs and follow mode. If the prompt fails to
return within 110 seconds or the command scrolls away, inspect the pane.
The client leaves the remote command alone.

## Run scripts from Git

Reuse published scripts by changing their arguments. For new logic, even
a one-off, write and test the script locally, then commit and push it.
Keep long parameter lists in a committed config. Keep secrets out of Git.
Never paste script bodies into the pane or assemble files there.

For a script on the current tracked branch, run `git pull --ff-only` in
the clean login checkout and verify the revision before invoking the file.

## Account for GPU time locally

The shell has no submission guard. A direct request for specific experiments
authorizes those runs, including routine startup and evaluation. Use the
requested duration or the one established in context. Record a separate
ledger entry covering their wall limits without asking for a budget.
For example, three 30-minute training jobs with 38-minute wall limits
use a tracking entry of 114 minutes and three parallel slots. Leave other
allowances intact unless the user explicitly includes these runs in one.

For open-ended exploration, agree on a GPU allowance before choosing how
many jobs to launch. Use one budget name per grant across all agent sessions.
The local ledger shares reservations and parallel limits across linked
worktrees. Include any jobs from the same grant submitted outside the ledger.

Example for an authorized 20 GPU-minute grant with two parallel slots,
reserving ten minutes for one single-GPU job. Inspect existing budgets
first. Create a budget only once. The status totals are in seconds.

~~~bash
python -m snellius status
python -m snellius budget trial --minutes 20 --parallel 2
python -m snellius reserve trial 10
~~~

Use the printed token in place of TOKEN below. In the clean Snellius clone,
verify the published revision and test the resource request. Submit once
with the same time limit as the reservation.

~~~bash
cd ~/so-101-rl
git pull --ff-only
git rev-parse HEAD
sbatch --test-only -t 10 snellius/train.sbatch "$(git rev-parse HEAD)" lift.updates=2
sbatch --no-requeue -J TOKEN -t 10 snellius/train.sbatch "$(git rev-parse HEAD)" lift.updates=2
~~~

On the desktop, immediately associate the returned numeric ID with the hold.

~~~bash
python -m snellius record TOKEN JOBID SUBMITTED 0
~~~

For sweeps use a parameterized script such as `snellius/network.sbatch`.
Reserve each independent job separately. For a sequence inside one allocation
reserve its entire wall limit. Inspect progress directly on Snellius.

~~~bash
squeue --me
tail -n 40 slurm-JOBID.log
sacct -X -j JOBID -o JobIDRaw,JobName%32,State,ElapsedRaw,ExitCode
tail -n 1 outputs/policies/snellius-JOBID/train.jsonl
~~~

Verify the job ID and token. Record the observed state and elapsed seconds
locally. For example, if the final record says COMPLETED after 347 seconds:

~~~bash
python -m snellius record TOKEN JOBID COMPLETED 347
python -m snellius status
~~~

A final state releases unused time. Record failures and cancellations with
their actual elapsed time too. Existing tracked jobs use the same record
command. The panel shows the last local snapshot, including older results.
Place downloaded histories in `outputs/snellius/controller/results/JOBID/`
or a named case subdirectory to view them there.

If a submission reply is lost, keep the reservation. Inspect the pane,
`squeue --me` and `sacct -X --name TOKEN -S now-30days`. Allow for accounting
delay. Only after independently confirming no job was accepted use
`python -m snellius release TOKEN --confirmed-not-submitted`. The bridge
does not retry, monitor, cancel or repair jobs.
