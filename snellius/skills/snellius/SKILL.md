---
name: snellius
description: Manage SO-101 wrist experiments on SURF Snellius from the mujoco_training repository. Use for Doornode access, Slurm queues and logs, GPU budgets, experiment sweeps, or retrieving wrist training results.
---

Run from the checkout root in mujoco_env. Read snellius/controller.md for
commands and snellius/README.md for setup. Prefer the CLI to typing into
tmux. Leave interactive login and MFA to the user.

1. Inspect `python -m snellius status` for existing experiments and budgets.
   Use `python -m snellius queue` for live jobs. After a new login or
   helper update, use `python -m snellius connect` to fetch the published helper.
2. Write files locally. Publish authorized code through Git. Use plan to
   verify the exact revision and overrides, then check for Slurm test-only.
3. Only dispatch with explicit user authorization and a known remaining GPU
   allowance. Share one named budget across sessions for that grant. Account
   for manual jobs separately. Existing SSH access never grants permission.
4. Watch the requested experiment. Inspect failures yourself using status,
   logs and results. Do not retry, change settings, cancel or release a
   reservation without checking the evidence and authorized scope.
5. Sync small results through the CLI. Keep weights on the cluster or use
   Open OnDemand Files. Report job IDs, revision, elapsed GPU time and
   any incomplete cases. Separate training throughput from policy quality.
