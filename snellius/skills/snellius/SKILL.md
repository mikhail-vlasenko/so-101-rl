---
name: snellius
description: Manage SO-101 wrist experiments on SURF Snellius from the mujoco_training repository. Use for Doornode access, Slurm queues and logs, GPU budgets, experiment sweeps, or retrieving wrist training results.
---

Run the CLI from the main checkout in mujoco_env, even for linked worktrees.
Use an explicit published revision in the experiment spec for branch work. Read snellius/controller.md for
commands and snellius/README.md for setup. Prefer the CLI to typing into
tmux. Leave interactive login and MFA to the user.

1. Inspect `python -m snellius status` for existing experiments and budgets.
   For live access use `python -m snellius shell 'squeue --me'` or
   `python -m snellius shell` with one ordinary command per line. Keep output
   short. Never paste encoded payloads, loaders or scripts into the pane.
   Inspect the pane after a timeout. No remote helper is needed.
2. Reuse a committed script when possible. For new logic, even a one-off,
   write and test a parameterized script locally, commit it and push it to
   GitHub. Fetch the published revision on Snellius and invoke the script
   with short arguments or a committed config. Never build scripts in the
   pane with heredocs, redirects, inline interpreters or encoded text.
   For sweeps, use plan to verify the revision and overrides, then check
   for Slurm test-only.
3. Only dispatch with explicit user authorization and a known remaining GPU
   allowance. Share one named budget across sessions for that grant. Account
   for manual jobs separately. Existing SSH access never grants permission.
4. Watch the requested experiment. Inspect failures yourself using status,
   logs and results. Do not retry, change settings, cancel or release a
   reservation without checking the evidence and authorized scope.
5. Use Open OnDemand Files for downloads. Import local metrics with
   `python -m snellius sync JOBID --from-dir DIR`. Report job IDs, revision, elapsed GPU time and
   any incomplete cases. Separate training throughput from policy quality.
