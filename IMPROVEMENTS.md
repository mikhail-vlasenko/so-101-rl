# What helped the SO-101

This history tracks changes worth carrying into future experiments. Each entry
compares against its own baseline. Gains across rows can overlap, especially
when a faster start leaves more time for harder training.

## 2026-12-20 · Wrist-camera lift

- **[Keep the transformer's history during evaluation](training.md#transformer-memory-check-on-the-local-rtx-4090).**
  Clearing the cache every tick gave **393/512** ten-second lifts on nominal
  workspace starts. Keeping the same policy's cache gave **478/512**.
  Both lifted all 512 easy starts. With full randomization the counts were
  **60 and 84** before training on that variation. Training through 71%
  of the randomization ramp raised full-randomization lifts to **144/512**
  with history, while nominal lifts fell to **459/512**. This single-seed
  check uses two layers of up to 150 cached keys and values per head. It
  tests history use within each checkpoint and leaves the GRU comparison open.

## 2026-12-20 · Panel run history

- **[Keep run links across restarts](tests/panel/test_panel_runner.py).**
  Previously a panel restart lost every run URL and could reuse a log filename.
  SQLite now preserves launch details and exit codes beside the logs. Two
  startup checks recovered all 118 existing log files with their exit codes.
  Those older runs are read-only because the command echoes lack the original
  form values. A restart still stops live jobs and never reattaches to a process.

## 2026-12-19 · Wrist-camera lift

### Learning the task from scratch

- **[Reward finishing the lift](training.md#reward-on-early-termination).**
  A secure partial lift for 15 ticks used to pay **8.40** discounted reward
  versus **6.64** for finishing in six. A per-tick cost now caps reward before
  success at zero. This removes an incentive to stall when success ends the
  episode. We changed the starts too, so the training gain is shared.
- **[Learn above the sponge first](training.md#gradual-lift-curriculum).**
  Start with basic reach, grip and lift rewards, nominal sensors and no
  domain randomization (DR). At 90% lifts over ten training updates, replace
  close starts with workspace starts over 25 updates. At 90% again, gradually
  add extra shaping and DR over 100 updates.
  [All 16 runs starting at full difficulty](training.md#starting-with-the-final-reward-and-full-randomization)
  finished with zero evaluation lifts. With the new reward and curriculum,
  [B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749111)
  reached 90% workspace training success in **26 min 41 s**, then scored
  **465/512 nominal** and **77/512 full DR** without demonstrations or
  scripted retries. Budgets differed. B is the 32 × 32 RGB GRU with
  state-dependent spread starting at 0.32 and noise correlation 0.9.
- **[Give the easy stage a longer approach](training.md#varying-the-initial-approach).**
  Starting 34–69 mm above sponge center with wider position and yaw variation,
  up from 19–42 mm, raised lifts in the first ten workspace updates from
  **3.34% to 5.53%**. By workspace update 30 the trailing rates were **8.87%
  and 23.52%**. On this one seed the easy stage took 23 s longer and the
  gap largely closed by 100 workspace updates.

### Finding useful actions

- **[Keep exploration noise correlated across ticks](training.md#frozen-gru-exploration-audit).**
  At the same 6× spread, independent noise rescued **49/2,840** failed
  continuations. Correlated noise (ρ = 0.9) rescued **191/2,840**. This
  diagnostic intervened after a miss with frozen weights on 284 failed
  starts × 10 draws. [Short fine-tuning at low spread](training.md#learning-the-exploration-spread)
  showed little lift gain from correlation alone.
- **[Widen exploration when fine-tuning](training.md#wider-initial-exploration).**
  With correlation fixed at 0.9 and learned state-dependent spread, multiplying
  the checkpoint spread by six once raised mean-action lifts from **63.35%
  to 78.39%**. Recoveries after empty closure rose from **8.7 to 31.3** per
  1,024 starts. Most of the gain came from better first attempts. Global
  spread at 6× also reached **76.99%**. Across three seeds, wider adaptive
  exploration used 11% more active steps at equal update counts. Evaluation
  allowed 10 s without scripted actions.

### Matching the arm and camera

- **Fit the drive at the actual servo settings.** We recorded 23 bare-arm
  trajectories at [speed 1500 and acceleration 254](sysid_logs/sessions/20261219-230156-123663/fit.json).
  Across [six coordinated motions](sysid_logs/sessions/20261219-230156-123663/coordinated_validation.json),
  simulated versus recorded joint angle error fell from **3.26° to 0.49° RMS**
  over shoulder pan, shoulder lift and elbow. This measures replay accuracy
  without the wrist assembly. Real-arm lifting remains unverified.
- **Train with the fitted drive and vary the dynamics.** In 30 minutes on one
  A100, [original B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749111)
  reached the 90% workspace threshold at update 323 (26 min 41 s).
  [Fitted B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749280)
  reached it at update 256 (20 min 43 s). Replaying both on the fitted arm
  gave **81 → 188 lifts out of 512** with full DR and **436 → 449** nominally.
  Both used the original close starts and seed 31951. The new run also varied
  motor and payload parameters and reached full DR sooner. These results
  cannot isolate the acceleration setting.
- **[Train with camera and control delays](training.md#timing-randomization).**
  On 2,048 delayed starts, fine-tuning raised 10 s lifts from **87.6% to
  90.2%** and reduced mean sliding from **50.3 to 42.8 mm**. Table contact
  rose from 51.2% to 54.2%. This earlier controller used scripted recovery
  in both evaluations and assumed delay ranges.

### Running experiments

- **[Move batched physics to MuJoCo Warp](research/warp-bench.md#existing-environments-and-matched-physics).**
  The RTX 4090 replayed **992,890 lift steps/s** at 8,192 worlds versus
  **51,885** on 16 CPU threads. The 19.1× speedup covers physics replay
  only. Rendering, inference and PPO have separate costs.
- **[Allow more constraint rows](training.md#constraint-capacity-during-wrist-training).**
  Increasing capacity from 384 to 768 rows per world cost **0.2%** in
  median rollout time across six paired RTX 4090 batches, within timing
  variation. If a batch still overflows, training logs it and discards
  that batch without advancing PPO or the curriculum. Evaluation still
  rejects overflows.
