# Running wrist experiments through Doornode

The local CLI talks to the authenticated tmux pane described in the
[login guide](README.md). Run from the repository root in `mujoco_env`.
Sign in yourself and reserve the single SSH pane for the controller.
It expects the Snellius login prompt on intN with an empty ❯ line.
Manual commands in that pane bypass the controller lock.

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
as the next command to see the last remote exit code. The controller also
uses this for Git fetch, Slurm validation and cancellation.

Use short, noninteractive commands (one printable line up to 1024 bytes).
Use `head` or `tail` to fit output within 800 scrollback rows. Avoid pagers,
passwords, full-screen programs and follow mode. If the prompt fails to
return within 110 seconds or the command scrolls away, inspect the pane.
The client leaves the remote command alone. Manual submissions through
the shell bypass the budget ledger.

## Run scripts from Git

Reuse published scripts by changing their arguments. For new logic, even
a one-off, write and test the script locally, then commit and push it.
Keep long parameter lists in a committed config. Keep secrets out of Git.
Never paste script bodies into the pane or assemble files there.

For a script on the current tracked branch, run `git pull --ff-only` in
the clean login checkout and verify the revision before invoking the file.
For managed sweeps, the controller fetches the pinned commit and submits
its wrist batch script directly. No branch switch is needed.

## Inspect jobs and import results

~~~bash
python -m snellius connect
python -m snellius queue
python -m snellius status
python -m snellius status 30747556
python -m snellius logs 30747556
python -m snellius results 30747556
python -m snellius sync 30747556 --case area-128 --from-dir ~/Downloads/area-128
~~~

Connect runs `hostname -f` and queue runs `squeue --me`. No remote helper
installation is needed. Status without an ID reads the local ledger offline.
Status with an ID queries Slurm accounting, including for manual jobs.
Logs returns the last 40 lines. Results shows the latest training
record, available cases, checkpoint names and evaluation paths. Use
`--case NAME` for a subdirectory from the benchmark suites.

Download the run or case directory through Open OnDemand Files. Sync
imports the selected local directory's config, command, commit, training
history and evaluation metrics into the main checkout under
`outputs/snellius/controller/results/JOBID/`, with a case subdirectory
if selected. It leaves weights in the download directory and works offline.

## Plan, authorize and dispatch

~~~bash
python -m snellius plan snellius/example.yaml
python -m snellius check snellius/example.yaml
~~~

Plan is offline. It expands the Cartesian product in YAML order, resolves
the requested commit and composes Hydra against that commit's config.
Use a list of lists to sweep layer layouts. A single case has an empty
sweep mapping. Only committed changes are included. Check submits a
Slurm test-only request with the first case's resource envelope. It also
checks Git availability. Neither command starts a GPU allocation or
verifies the training environment on the compute node.

The following example is for an explicitly authorized 20 GPU-minute
allocation, at most two concurrent single-A100 jobs. Replace the values
with the actual grant. Use **one budget name per grant** across sessions
and sweeps. Creating a second name creates an independent allowance.
A login or an existing allowance alone does not grant authorization.

~~~bash
python -m snellius budget wrist-trials --minutes 20 --parallel 2
python -m snellius submit snellius/example.yaml --watch
python -m snellius budget wrist-trials
python -m snellius refresh wrist-smoke
python -m snellius resume wrist-smoke --watch
~~~

The ledger lives at `outputs/snellius/controller/jobs.sqlite3` in the
main checkout. Linked worktrees share the lock, job names, limits and
ledger. Independent clones, manual Slurm calls, other machines and other
budget names are outside its accounting. Totals are GPU seconds, not
SURF billing units. The wall limit includes startup and evaluation.
The controller reserves all planned cases at their full wall limit
in a single SQLite transaction. Once Slurm reports final elapsed time,
unused seconds are available again. Keep the database across sessions.

Submit creates an immutable experiment and fills free slots. With
`--watch` the CLI checks once a minute and dispatches remaining cases.
Ctrl+C stops the watcher. Existing jobs keep running. Refresh records
status only. Resume dispatches outstanding cases at the original commit.
Open Tools → Snellius cluster in the panel for a read-only local snapshot.
After sync, expand a downloaded history to see its curve. This also works
for manually submitted jobs and named benchmark cases. Reload the
page after a refresh or sync. The web server never accesses the gateway.

## Operator decisions

There are no automatic retries, configuration changes, cache repairs or
cancellations. Slurm requeue is disabled. A failed or cancelled case stops
watched dispatch once observed. Other running jobs continue. Inspect
the state, exit code and logs before deciding what to do.

- Cancel one tracked job with `python -m snellius cancel JOBID`. Cancel a
  planned case using its token. Refresh to confirm the final Slurm state.
- After review, use `resume NAME --acknowledge-failures` to dispatch
  remaining cases only. To change or repeat a case, plan a new named
  experiment within the same grant.
- A lost submission reply leaves a SUBMITTING reservation. Refresh looks
  up the unique Slurm name. If no match is visible, inspect the pane,
  queue and accounting and allow for accounting delay. Only after
  independently confirming that no job was accepted, run
  `python -m snellius release TOKEN --confirmed-not-submitted`.
- When the gateway disconnects, sign in again and run connect and
  refresh. Never resubmit just because the terminal disconnected.
