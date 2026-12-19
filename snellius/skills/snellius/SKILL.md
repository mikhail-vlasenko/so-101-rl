---
name: snellius
description: Use the SO-101 Snellius shell, account for shared GPU time, and run or inspect Slurm jobs through Doornode.
---

Run from the main desktop checkout in mujoco_env, including for branch
experiments. Read snellius/controller.md for examples and snellius/README.md
for setup. Leave login and MFA to the user.

1. Check local allowances with `python -m snellius status`. For authorized
   live access use `python -m snellius shell 'squeue --me'` or the interactive
   shell. Type short ordinary commands. Inspect the pane after a timeout.
2. Reuse committed scripts. Write and test new scripts locally, even for
   one-offs. Commit and push, fetch the revision and verify it before running.
   Put long arguments in a committed config. Never paste code or encoded data.
3. Require explicit permission and a known GPU budget before launching.
   Share one budget name per grant across sessions. Reserve each single-GPU
   job locally before sbatch. Use its token as the Slurm job name, set the
   matching wall limit and disable requeue. Record the returned ID immediately.
4. Read squeue, sacct, logs and result files directly. Check progress yourself.
   Verify job identity and final ElapsedRaw before updating the ledger. Hold
   uncertain reservations. No automatic retries, repairs or cancellations.
5. Use Open OnDemand Files for downloads. Report job IDs, revision, GPU time,
   incomplete cases and results. Distinguish throughput from policy quality.
