# What helped the SO-101

This history tracks changes worth carrying into future experiments. Each entry
compares against its own baseline. Gains across rows can overlap, especially
when a faster start leaves more time for harder training.

## 2026-12-20 · Visual exploration in the closed drawer

- **[Combine visible masks, a privileged critic and episodic novelty](conf/recipe/drawer_visual.yaml).**
  From [global-spread lift](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996),
  [job 30762168](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762168)
  retrieved **256/256** after 19m55s on one A100. With identical masks,
  [no bonus](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762169)
  opened zero drawers and [a fresh sensor critic](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762170)
  opened 107 but retrieved none. Same seed 49201, default learning rate
  and evaluation seed 7849. The successful policy had no table strikes
  but 74 solver flags. The result is specific to this learning rate and
  training seed. The 30-minute lift parent is a separate training cost.
  The critic comparison changes both inputs and initialization. Visible
  handle labels are a perception prior. The wrist bonus has no event
  labels and the original delayed external reward is unchanged.
- **[Slower PPO also solved it without a bonus](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762891).**
  On the same parent and training seed, 0.00008 → 0.00003 with the split
  masks and privileged critic also retrieved **256/256** with zero table
  strikes and 57 solver flags. The [matched sensor-only run](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30757883)
  opened 49 and retrieved none. With novelty difference the same change
  took retrievals from [0/256](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30757888)
  to [197/256](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762876).
  This supports the supervision package on this seed. It does not show
  that exploration requires a curiosity bonus or isolate the effect of
  the handle mask.
- **[Extend the hold after retrieval](research/visual_results.md).**
  On desktop seed 31951, the default-rate episodic policy retrieved
  1,021/1,024 at 20 minutes but held only 73 at the deadline. Ten more
  minutes without the bonus at a lower learning rate, requesting a two-second
  hold, gave 1,024 retrievals and 1,023 retained on those starts. On two
  further evaluation seeds it retrieved 2,046/2,048 and retained 2,038.
  Fixed cabinet and sponge layout, simulator only. One training lineage
  with three changes made together. The lift parent took a separate
  30 minutes.

## 2026-12-20 · Snellius desktop

- **[Restore the terminal after it closes](snellius/README.md#automatic-terminal-recovery-on-the-desktop).**
  Losing the Ghostty window twice prompted a recovery test. With the optional
  timer active, detaching the viewer reopened one window on the same SSH
  process. The running job remained accessible. An attached window suppressed
  duplicates. This covers a lost viewer while tmux and SSH are still alive.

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

### Exploration with the fitted arm

**A simpler global spread learned fastest on this seed.** We changed one
setting at a time from B (adaptive spread, initial σ = 0.32, ρ = 0.9).
Each GRU trained from scratch for 30 minutes on one A100 with seed 31951,
the original 19–42 mm starts and the same shared initial weights. The gate
is 90% workspace lifts in training. Each evaluation used mean actions for
10 s on 512 matched starts per condition (seed 918731), without scripts or
demonstrations. Recoveries count lifts after an empty closure and reopening.

| Run | Easy gate | Workspace gate | Updates at full DR | Nominal lifts | Full DR lifts | Recovered / retried at full DR |
|---|---:|---:|---:|---:|---:|---:|
| [B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749280) | 1m57s | 20m43s | 15 | 449 | 188 (36.7%) | 13 / 43 |
| [Global spread](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996) | 2m06s | 17m34s | 57 | 466 | 321 (62.7%) | 42 / 96 |
| [Independent noise](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749998) | 3m48s | 19m31s | 33 | 464 | 314 (61.3%) | 19 / 65 |
| [Narrow start, σ = 0.16](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749999) | 1m42s | Missed | 0 | 466 | 56 (10.9%) | 0 / 70 |

- **Correlation helped early.** At ten minutes, B averaged 64.7% lifts over
  ten training updates versus 43.9% with independent noise.
  Independent noise then passed the workspace gate sooner and finished ahead
  of B. The [frozen-policy result](training.md#frozen-gru-exploration-audit)
  shows improved discovery after a miss. It does not establish a general
  training advantage.
- **Earlier progress bought more practice under DR.** Over just the first
  15 full-DR updates, training lifts already averaged 26.7% for B, 40.8%
  for global spread and 44.6% for independent noise. Learning rates still
  differed because they decayed with time. Narrow spread finished at 88.75%
  in workspace training and never saw DR. The top two policies differ by
  only seven held-out lifts and change two settings relative to each other.
- **[Continue training at full DR](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749995).**
  Another hour raised B from **188 to 334 lifts (36.7% to 65.2%)**. On the
  same 512 starts it gained 167 lifts and lost 21. Recoveries rose from 13
  to 33, while nominal lifts slipped from 449 to 445. This continuation
  kept the policy, learned spread and auxiliary decoder, with a fresh Adam
  optimizer and training seed 31952. Training lifts rose from 55.3% at
  30 minutes to 59.9% at 60 minutes. The extra hour had diminishing returns.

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
