---
name: snellius
description: Use the SO-101 Snellius shell, account for shared GPU time, and run or inspect Slurm jobs through Doornode.
---

Run from the main desktop checkout in mujoco_env, including for branch
experiments. Read snellius/controller.md for examples and snellius/README.md
for setup. Leave login and MFA to the user.

1. Check existing jobs with `python -m snellius status`. For authorized
   live access use `python -m snellius shell 'squeue --me'` or the interactive
   shell. Type short ordinary commands. Inspect the pane after a timeout.
2. Reuse committed scripts. Write and test new scripts locally, even for
   one-offs. Commit and push, fetch the revision and verify it before running.
   Put long arguments in a committed config. Never paste code or encoded data.
3. A direct request to run specific experiments authorizes those jobs.
   Use the count, settings and duration from the request and conversation.
   Allow routine startup and evaluation time. Do not ask for a GPU budget
   or charge these jobs against a previous sweep unless the user says so.
   For example, launch three requested 30-minute runs even if an earlier
   exploration allowance is exhausted. Honor any explicit limits.
   For open-ended exploration where you choose how much to run, agree on
   a GPU budget first and share one budget name per grant across sessions.
   For tracking a fixed request, create a separate ledger entry sized to
   the requested jobs' wall limits without asking for confirmation.
   Request one full A100 per job with `--partition=gpu_a100`. Use
   `gpu_h100` only if the user explicitly requests an H100 for that run.
   Never use MIG partitions, even for short tests or when queues are busy.
   Reserve each single-GPU job under the appropriate entry before sbatch.
   Use its token as the Slurm job name, set the matching wall limit and
   disable requeue. Record the returned ID immediately.
4. Ignore projected start times from Slurm, including `sbatch --test-only`
   and `squeue --start`, when deciding whether to submit or keep a job queued.
   Jobs can start much earlier. Use `--time` for the maximum runtime after
   allocation, including startup and evaluation. Allow for queue waits,
   especially overnight. If nothing starts for hours during the day, check
   the pending reasons and report the delay. Only set `--deadline` when
   the user specifies a fixed finish time. Check the cluster time zone first.
5. Read squeue, sacct, logs and result files directly. Check progress yourself.
   Verify job identity and final ElapsedRaw before updating the ledger. Hold
   uncertain reservations. No automatic retries, repairs or cancellations.
6. Use Open OnDemand Files for downloads. Report job IDs, revision, GPU time,
   incomplete cases and results. Distinguish throughput from policy quality.
