# Cross-task metrics

Read this before changing a task, rollout, evaluator or W&B field. See
[the dashboard contract](../../training.md#comparing-tasks-in-wb).

- Define success once in the task. Pass the first successful control tick and
  the first terminal tick separately to the shared scorer. Use one-based ticks
  and a value beyond the deadline for a missing event. Failed terminals, timeouts
  and successful episodes must partition the scored starts.
- Use `Episodes` for training and held-out control, contact and outcome rates.
  Stop at the terminal tick inclusive. Exclude padding and easier rehearsals.
  Keep all active training steps in throughput. Report time to success only
  for wins as a fraction of the full episode budget.
- Use `Condition` for unassisted evaluation. Pair mean and sampled starts within
  each supported randomization profile. Derive short and full success from the
  same trials. Omit unsupported conditions and undefined statistics.
- Default history charts to trainer wall time (`progress/seconds`). Preserve
  `progress/steps` for sample efficiency and iteration for upload resumption.
- Derive filters from resolved settings and actual initialization. Keep local
  paths private. Map shared keys once in
  `schema.py` and keep task diagnostics separate. Publish only the current
  trainer and evaluator formats. Handle historical migrations separately.
  The publisher runs without PyTorch, Hydra or the simulator.
- Test a short win, a late win and a miss, plus a failed terminal or rehearsal
  where applicable. Check the resulting W&B keys with a fake run. Never upload
  test data or change an existing dashboard during verification.

## Run naming

Choose `lift.run_name` when planning a comparison. Use short, parallel
labels that tell the reader what changed, such as `low-lr` and `high-lr`,
or `baseline` and `no-latency`. Use `gru` and `transformer` only when
comparing architectures. Reuse the same label across seeds. Leave the task,
seed, run ID and unrelated settings out of the name.
