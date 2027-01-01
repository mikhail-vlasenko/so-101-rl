# What helped the SO-101

High-signal changes worth carrying into future experiments. Routine runs,
bugfixes, and implementation details live in Git history and `research/`.
Each bullet records baseline → outcome, key caveats, and evidence links.

## Lift: architecture, PPO & exploration

- **2026-12-28 · Generic clean-state `Gated BN-RND` replaces close starts (now default).**
  Starting directly across the full workspace with training-only batch-normalized
  RND on clean simulator physics state (`lift.curiosity.method=rnd_bn_gated`,
  linearly gated to zero at `rolling_sr >= 0.50`) set a new Full DR lift record
  on `staged_drive` (`31.1M` steps, L4, `eval_seed=918731`, seed 31951):
  **428/512 (83.6%)** Full DR / **93.4%** nominal (`74.6%` worst-group `tall`,
  `0.74 N·s` table impulse, `50%` Full DR at `12.41M`, gate closed at `4.84M`),
  beating both the previous record with close starts (`boot-s31951`: `79.3%` DR /
  `90.6%` nom / `15.28M` to 50%) and matched no-RND workspace starts
  (`no-easy-base`: `76.6%` DR / `90.8%` nom / `1.64 N·s` / `17.52M` to 50%).
  Keeping close starts alongside `Gated BN-RND` closed the curiosity gate early
  on trivial starts (`0.92M`) and hurt (`76.6%` / `71.3%` DR). Close starts were
  retired and `rnd_bn_gated` made the default across non-sensor-only tasks.
  Evidence:
  [no-easy-rnd-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-noeasy-rnd-31m-s31951) vs.
  [no-easy-base-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-noeasy-base-31m-s31951),
  [done-rnd-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-done-rnd-31m-s31951),
  [done-rnd-s42](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-done-rnd-31m-s42).
- **2026-12-28 · Single linear advisory `p_done` head (pure BCE, no VLM).**
  Supervising a single linear completion logit (`lift.ppo.done_weight=0.1`,
  positive from the first completed `hold_tick`, zero RL reward or early-stop
  hook) achieved **95.7–97.6%** held-out precision and **1.4–2.5%** false stops
  (`45.9–66.4%` valid stops) across Full DR lift runs (`threshold=0.90`,
  `streak=1`), while improving hold cleanliness (`done-only` vs. `boot-s31951`:
  `78.5%` vs. `79.3%` DR, impulse `0.69` vs. `1.62 N·s`, `12.20M` vs. `15.28M`
  to 50% DR). Advisory only; recall on Full DR still leaves ~20–35% of wins
  unstopped. Evidence:
  [done-only-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-done-31m-s31951),
  [no-easy-rnd-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-noeasy-rnd-31m-s31951).
- **2026-12-27 · Time-blind critic + timeout truncation bootstrapping.**
  Removing `tick/limit` from `privileged` in `LiftEnv.observe()` and
  bootstrapping $\gamma V(s_{T+1})$ for non-terminal timeouts in `targets()`
  (via TorchRL's explicit `done` vs. `terminated`) sped up `staged_drive`
  workspace convergence **2.3×** (90% gate at **6.53M / 5.60M** vs.
  `12.81M / 15.01M`) and raised held-out Full DR lift by **+34.6 pp** across
  two matched seeds on a pure `CNN → GRU → actor` + aux-geometry policy (no
  GRU skip, 31.25M steps, L4, `eval_seed=918731`):
  seed 31951 **225/512 (43.9%) → 406/512 (79.3%)** (nominal `75.0% → 90.6%`),
  seed 42 **219/512 (42.8%) → 392/512 (76.6%)** (nominal `89.3% → 90.0%`),
  setting a new Full DR record without increasing `time_to_success_fraction`
  (`0.434` vs. `0.430`). Mechanism: with negative `tick_cost`, finite-horizon
  `done[-1]=True` made $V(s, t)$ ramp from `~−100 → 0` by clock alone, masking
  grasp state quality. Caveat: seed 31951 often dropped after completing the
  6-tick hold during continued 10 s replay (`final=14.5%`, `impulse=8.67 N·s`),
  whereas seed 42 held cleanly (`final=72.7%`, `impulse=2.21 N·s`).
  Evidence:
  [boot-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-boot-31m-s31951) vs.
  [master-s31951](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-master-31m-s31951),
  [boot-s42](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-boot-31m-s42) vs.
  [master-s42](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-master-31m-s42).
- **2026-12-26 · Training-only 8-dim aux geometry head on single-CNN GRU.**
  Adding `net.geometry` (`geometry_weight=0.35`, gripper-local 3D alignment
  regression from `visual`, unused at inference) accelerated `staged_drive`
  workspace convergence ~3× (90% gate at **8.76M** vs. missed at 25M) and
  raised Full DR eval from **48/512 (9.4%) → 307/512 (60.0%)** (nominal
  `81.4% → 87.1%`, seed 31951, 25M steps, L4). A GRU skip alone gave no gain
  (`34/512 = 6.6%`) and was dropped, keeping a pure `CNN → GRU → actor` path
  with no memory bypass. On this single-CNN architecture, **adaptive spread
  beat global spread** (`307/512 = 60.0%` vs. `277/512 = 54.1%`, 3.1M steps
  earlier to the workspace gate), reversing the old 2-CNN result. Single seed
  so far; omitted on `sort`, `sensors_only`, and `drawer_visual`.
  Evidence: [geom-skip](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-geomskip-step-s31951),
  [global](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-geomskip-global2-s31951),
  [skip-only](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-skiponly-s31951),
  [no-geom](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-lift-steplr-s31951).
- **2026-12-26 · Step-based LR and separate actor/critic gradient clipping.**
  Replaced wall-clock LR decay with step/update-based `lr_fraction` (never
  reading `elapsed/seconds`) and clipped policy/encoder gradients separately
  from critic gradients (stopping ~60-norm value gradients from shrinking
  ~0.3–1.0 policy gradients). Retired KL-adaptive LR after A/B runs showed
  AR(1) `kl_cond/kl_marg` swings ~10× across regimes (`0.12×` smooth → `1.2×`
  under Full DR) and shared-LR throttling starved the CNN/GRU/critic.
  Evidence: [research/ppo_fixes.html](research/ppo_fixes.html).
- **2026-12-20 · Old 2-CNN exploration sweep (qualified by 2026-12-26).**
  On the retired 2-CNN residual net (seed 31951, 30 min A100), global spread
  ([30749996](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30749996):
  **321/512 = 62.7%** Full DR, `466/512` nominal) and independent noise
  ([30749998](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30749998):
  `314/512 = 61.3%`) beat adaptive spread
  ([30749280](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30749280):
  `188/512 = 36.7%`, rising to `334/512 = 65.2%` after +1 h continuation
  [30749995](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30749995));
  narrow `σ=0.16` missed the gate (`56/512`). Unequal full-DR update counts.
- **2026-12-19 · Pre-success tick cost + staged curriculum.**
  Capping pre-success dense reward at zero removed stalling (`8.40` vs.
  `6.64` discounted reward); staging close → workspace → DR took Lift from
  **0/16** runs solving full difficulty from scratch to **465/512** nominal /
  **77/512** DR ([30749111](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30749111),
  [research/wrist.md](research/wrist.md#starting-with-the-final-reward-and-full-randomization)).
  Longer close starts (34–69 mm vs. 19–42 mm) accelerated early workspace
  transfer (`8.87% → 23.52%` by update 30, closing by update 100).
- **2026-12-19 · Correlated AR(1) exploration (`ρ=0.9`) & wider fine-tune spread.**
  On frozen failed continuations, `ρ=0.9` rescued **191/2,840** vs.
  **49/2,840** independent; `6×` spread during fine-tuning raised lifts
  `63.35% → 78.39%` (`76.99%` global, 11% more active steps;
  [research/wrist.md](research/wrist.md#frozen-gru-exploration-audit)).

## Multi-task Workbench

- **2026-12-30 · Relaxed placement/fixture completion + delta-distance 3D carry + workspace-wide `drop` starts solves all 12 tasks (`94.75%` held-out).**
  Dropping the `carried` memory flag and `7.5 cm` withdrawal gates from `Sort`
  placement/fixture completion (`settle_ticks: 6 → 3`, `hold` unchanged),
  randomizing `drop_left/drop_right` starts across the full tabletop workspace,
  and rewarding non-exploitable per-cm 3D distance reduction from `start_dist`
  (`carry / pitch`, running-max gated) raised 24M held-out 12-task eval
  (`interactions_dense`, `w960, b9600, lr=5e-4 → 2e-4, s32, seed=241, eval_seed=918731`,
  `48.7 min` on L4) from **62.88% (7,244/11,520, `0.03%–1.69%` floor placement)
  → 94.75% (10,915/11,520)**, with **96.80% mean floor-start placement**
  (`sponge_left 94.9%`, `sponge_right 97.4%`, `brick_left 95.4%`, `brick_right 99.5%`,
  `all_placements 88.13%`, `all_goals 53.65%`), `95.4%/93.8%` holds,
  `100.0%/84.0%` drawer, `94.0%/94.8%` switch, `90.0%/97.9%` drops, `0.36%`
  wrong object, `0.07%` wrong tray, and `5.67%` `solver_limit`. Interestingly,
  the policy lifted into the left tray (`89–92%` lift) and slid/pushed over the
  rim into the right tray (`2–6%` lift, `97–99.5%` SR). Caveats: single seed,
  `size=32`, no visual/dynamics DR yet, and `GoalCurriculum` still gates
  placement goals on `_lift` rather than `_success` (so pushing-based goals
  waited for the `mix_start=0.55` fallback floor).
  Evidence:
  [mt-w960-b9600-delta3d-relaxed](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-delta3d-relaxed-24m-s241) vs.
  [mt-w960-b9600-lr70](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-24m-s241),
  [mt-w960-b9600-carry3d-mixgate](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-lr50-20-carry3d-mixgate-24m-s241).
- **2026-12-29 · Stage 1 `interactions_dense`: `scenemix` + low-weight per-goal RND (`0.01`) + fast PPO (`lr=5e-4, epochs=4`).**
  On 10 everyday-phrasing tabletop tasks (`bge_small`, 2-layer GRU + `SpatialQueries`,
  L4, seed 241, `eval_seed=918731`), combining distractor mixing (`curriculum.enabled=true`)
  with `curiosity.weight=0.01` (down from `0.04`, which competed with dense lift
  shaping) and `lr=5e-4 → 1e-4, epochs=4` lifted 24M held-out eval from
  **43.8% (2,101/4,800) → 57.7% (2,768/4,800)** and at 40M reached **59.04%
  (2,834/4,800 — 98.4% of the 60% non-placement ceiling)** with `0.08%` wrong
  object, `95.2%/96.9%` sponge/brick holds (near/far symmetric, solving the
  historical `far_sponge` gap), and `95–98%` right-object lifts on placement
  tasks. `SpatialQueries` beat a wider late-concat CNN (`ch=64, vis=256`:
  `36.4%`, 20% slower, `4.7%` wrong object), and 2-layer GRU beat 1-layer
  (`38.7%`, `0%` objects). Floor-start placements remained `~0%` at `set_down=0`.
  Evidence:
  [mt-atoms-dense](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-atoms-24m-s241) →
  [mt-scenemix-rnd01](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-scenemix-rnd01-24m-s241) →
  [mt-fastppo-rnd01](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-fastppo-rnd01-24m-s241) →
  [mt-champ-40m](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-champ-40m-s241);
  ablations [mt-rich-concat](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-rich-concat-24m-s241),
  [mt-1layer](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-1layer-24m-s241).
- **2026-12-29 · Large-rollout / large-batch PPO (`worlds=960, batch=9600`) on `size=32` + flatter LR (`5e-4 → 2e-4`).**
  On 12-task `interactions_dense` (`loaded_drop=true`, 24M steps, L4, seed 241),
  scaling `worlds=480, batch=4800, lr=5e-4` → **`worlds=960, batch=9600, lr=7e-4 → 1.4e-4`**
  cut wall time **32%** vs `size=64, w480` (**42.6 min**, `71.4 ep/s` vs `62.6 min`,
  `48.4 ep/s`) and raised held-out eval from **49.81% (`s32 w480`) / 55.66% (`s64 w480`) → 62.88%
  (7,244/11,520, 94.3% of the 66.7% non-placement ceiling)** with `0.29%` wrong
  object, `89.0%/87.7%` holds, `88–90%` placement lifts, and `100%/94.7%`
  `drop_left/right`. Pushing further to `w1440, b14400, lr=1e-3` was faster
  (`38.3 min`) but regressed (`58.59%`, `1.74%` wrong object), and `w1920` OOM'd
  on L4 (22.5 GiB). With `set_down=2.0`, a flatter **`lr=5e-4 → 2e-4`** schedule
  eliminated a `1.17` KL spike (`peakKL=0.054`), halved `wrong_object`
  (`0.98% → 0.49%`), and lifted placement lifts `+10–20 pts` (`60–68%` vs `48–54%`).
  Caveat: at `w480`, `size=32` still trailed `size=64 area2` (`-5.9 pts`, `4.4×`
  wrong object), so `64 → area2` should be restored when adding visual DR.
  Evidence:
  [mt-loaded-drop](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-loaded-drop-24m-s241),
  [mt-loaded-drop-s32](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-loaded-drop-s32-24m-s241) →
  [mt-w960-b9600-lr70](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-24m-s241),
  [mt-w960-b9600-setdown2](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-sd2-24m-s241),
  [mt-w960-b9600-lr50-20-sd2](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-lr50-20-sd2-24m-s241).
- **2026-12-29 · Placement failure diagnosis: separate `drop` tasks and 3D `carry` do not replace 2D `carry` + lowering/release shaping.**
  200-vs-400 tick GPU diagnostics (`n=960`/goal) proved horizon (`200` ticks) is
  not the bottleneck: `mt-w960-b9600-lr70` (2D XY `carry`, `set_down=0`) carries
  `71–88%` to dead-center (`0.5–1.2 cm` XY) by ticks `70–94`, leaving `110+` ticks
  while hovering at `12–19 cm` (`0%` release even at `400` ticks), whereas
  separate `drop_left/right` prompts solve in `23` ticks (`95–100%`) without
  transferring to floor-start `"put X in the Y tray"` prompts. Adding `set_down=2.0`
  produced the first real held-out floor placements (`brick_left 6.5%` / `9.0%` at
  `400t`, `brick_right 2.9%` with `minZ=8.9 cm`, `supp 9% → rel 4%`), while
  replacing 2D `carry` with a `2*pitch`-scaled 3D `carry` pulled `minZ` down
  (`4.3–10.1 cm`) at the cost of breaking XY carrying (`carry 0–36%`, `minXY 4.8–12.1 cm`,
  `0.1%` floor placements despite `59.02%` overall / `65–71%` lifts).
  Evidence:
  [mt-w960-b9600-carry3d-mixgate](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-mt-w960-b9600-lr50-20-carry3d-mixgate-24m-s241).
- **2026-12-24 · 10-command Workbench on single-CNN 2-layer GRU + segmentation.**
  Adding mask supervision to the 2-layer curriculum raised 60 min A100 success
  **3,139 → 4,035/4,800** and all-10 paired starts **0 → 209/480** while
  reducing active steps `34.7M → 27.8M` (seed 241, fixed sensors/dynamics),
  but `far_sponge` remained **1/720**
  ([research/multitask.md](research/multitask.md#single-cnn-on-a100),
  [research/one_cnn.csv](research/one_cnn.csv)).
- **2026-12-21 / 2026-12-23 · Goal-conditioned object readout (retired architecture).**
  Selecting object features after shared vision lifted 6-command all-six
  paired starts **0 → 464/480** (4090) and **0 → 446/480** (A100), and unseen
  `brick_right` holdout **153 → 372/480**, though other holdouts remained weak
  (`6–56%`, single seed, fixed dynamics;
  [research/multitask.md](research/multitask.md),
  [research/multitask_snellius.csv](research/multitask_snellius.csv)).
- **2026-12-21 · Layout curriculum on Workbench sorting.**
  Mastering fixed tray sides before swapping raised sort success
  **766 → 946/1,152** (seed 43, ~24M steps, fixed dynamics), but swapped
  orange stayed `0/192` ([research/sort_layout.csv](research/sort_layout.csv)).

## Drawer retrieval & Sponge machine

- **2026-12-28 · Sparse 2-step drawer retrieval solved with default `Gated BN-RND` + `p_done`.**
  Transferring a `done-only` lift parent (`s31951`) into unassisted drawer
  retrieval with zero drawer-specific reward shaping (`done_weight=0.1` +
  `rnd_bn_gated`, seed 49201, L4) reached **256/256 (100.0%)** held-out success
  (`dr_on` mean & sampled, `99.6%` `dr_off`), **100.0%** `done_valid_stop`,
  **0.0%** `done_false_stop` / table contact / empty closures (`90%` train at
  `6.86M` steps, gate closed at `5.09M`); seed 49202 reached `95.7%` train
  (`96.7%` `done_precision`) by `7.71M`. Sim-only, fixed drawer layout.
  Evidence:
  [drawer-rnd-s49201](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-drawer-rnd-s49201),
  [drawer-rnd-s49202](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-colab-l4-drawer-rnd-s49202).
- **2026-12-20 · Visual drawer retrieval from lift parent (`30749996`).**
  Visible handle masks + privileged critic + episodic novelty solved
  **256/256** (vs. `0/256` no-bonus at default LR and `0/256` sensor-only
  critic, seed 49201; [30762168](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30762168)),
  though slower LR (`8e-5 → 3e-5`) also solved `256/256` without a bonus
  ([30762891](https://forge.coreweave.com/wandb/mvlasenko/robot-arm/runs/wrist-snellius-30762891)).
  A 10 min no-bonus 2 s-hold fine-tune raised deadline retention
  `73 → 1,023/1,024` (fixed layout, sim-only;
  [research/visual_results.md](research/visual_results.md)).
- **2026-12-20 · Correlated lift transfer & milestone rewards in drawer.**
  Training from scratch gave `0` pinches; transferring `30749996` with
  `ρ=0.9` + `1.7×` spread retrieved `1,024 / 0 / 1,022` of `1,024` across
  three seeds vs. `0` for `ρ=0`. Milestone rewards raised 9 min 3-seed mean
  `57.8% → 99.4%`, and two-stage 2 s-hold fine-tuning retained `9,204/9,216`
  (fixed layout, separate 30 min parent cost;
  [research/drawer.md](research/drawer.md)).
- **2026-12-20 · Sponge machine transfer, rehearsal & memory caution.**
  Resetting exploration (`reset_spread=true`) or adding `set_down=2` unlocked
  lift → deposit transfer (`0/128 → 126/128` and `120/128` at 10 s;
  [research/sponge_machine.csv](research/sponge_machine.csv)). Raising deposit
  rehearsal `12.5% → 50%` retained `109/128` vs. `6/128` deposits at the
  delivery gate (`322` vs. `194` updates;
  [research/sponge_retention.csv](research/sponge_retention.csv)). Single-tray
  practice from an early parent learned both sides (`61/64` left, `59/64`
  right), whereas late left-only parents stayed locked left (`0/64` right;
  [research/sponge_single_tray.csv](research/sponge_single_tray.csv)). Under
  the old residual net (which had memory-bypass paths), supervised GRUs
  decoded the destination on `128/128` trials (`64/128` after reset) yet still
  placed **347/347** transfers left — showing hidden-state decoding alone does
  not prove causal memory control
  ([research/sponge_rule.csv](research/sponge_rule.csv)).

## Sim-to-real dynamics & throughput

- **2026-12-28 · Frozen wrist replay and preflight.** Simulation-only weights
  now run through the same CPU actor and ArmLoop path used for live control.
  Four replay ticks matched Warp raw targets exactly and profiles within
  `1e-5`. Hardware remains unverified. [Evidence and bench checks](research/frozen_wrist_rollout_report.md).

- **2026-12-19 / 2026-12-20 · Bare-arm motor SysID baked into `so101/so101.xml`.**
  Fitting speed 1500 / accel 254 on 23 bare-arm trajectories cut coordinated
  replay error from **3.26° → 0.49° RMS**
  ([coordinated_validation.json](sysid_logs/sessions/20261219-230156-123663/coordinated_validation.json))
  and raised fitted-arm Lift Full DR **81 → 188/512** (`30749111 → 30749280`).
  Loaded wrist payload and real-arm lifting remain unverified.
- **2026-12-19 · Latency randomization.**
  Fine-tuning with camera/encoder/command delays raised delayed 10 s lifts
  `87.6% → 90.2%` and cut sliding `50.3 → 42.8 mm` (table contact rose
  `51.2% → 54.2%`; earlier scripted-recovery eval, assumed delay ranges;
  [research/wrist.md](research/wrist.md#timing-randomization)).
- **2026-12-19 / 2026-12-20 · MuJoCo Warp, `area2` pooling & constraint headroom.**
  Moving batched physics to Warp sped up 4090 lift replay **19.1×**
  (`51.9k → 992.9k` steps/s at 8,192 worlds;
  [research/warp-bench.md](research/warp-bench.md#existing-environments-and-matched-physics)).
  Pooling `area2` frames once cut rollout buffer `3.52 → 0.88 GiB` and peak
  PyTorch VRAM `6.59 → 3.16 GiB`
  ([research/ppo_memory.csv](research/ppo_memory.csv)). Doubling constraint
  capacity (`384 → 768` rows) cost `0.2%` rollout time.

## 3D workbench

- **2027-01-01 · Shaped object releases.** In the [desk replay](research/tabletop_catalog.md#grip-and-clearance),
  inset 1 mm soles on the tapered eraser and hexagonal ink pad plus carton
  contact tuning reduced unstable releases from 19/68 to 0/68. The soles
  approximate flat support on trays. This checks fitted paths in CPU MuJoCo.

- **2027-01-01 · Open-drawer pickup clearance.** In the six-object
  [catalog replay](research/tabletop_catalog.md#grip-and-clearance), the lens
  struck the pull on two card deliveries and the moving jaw hit the floor
  on eight staple deliveries. Moving one slot inward 8 mm and setting a
  12 mm minimum pinch height cleared all 68 fitted paths. The smallest
  camera gap was 3.38 mm. Hardware clearance remains unverified.

- **2026-12-28 · Camera clearance at the open drawer.** Moving the two-object
  midpoint from 218 to 206 mm and narrowing yaw jitter from ±0.45 to ±0.22 rad
  reduced camera strikes from 16/64 to 0/64 on a [fitted-drive corner
  sweep](research/workbench_3d_audit_and_diversity_report.md#physical-checks).
  This trades yaw range for clearance on the tested approach. Policy success
  remains unmeasured.

## Mini-workbench: 2.5D language, capacity & completion (imitation)

- **2026-12-28 · Controller width & risk-sensitive `p_done` on the clean 2.5D desk.**
  Widening the clean dense-goal controller (`64 → 128` GRU, `4 → 8` queries,
  no mirroring/routing) raised 24-task success **68.8% → 75.8%** at 4,800
  updates (`78.4%` at 6,400, omitted `18.5%`, wrong lifts `644 → 993 / 61,440`;
  [research/language_capacity_report.md](research/language_capacity_report.md)).
  A causal risk-sensitive first-stop veto raised fresh Done precision
  **87.8% → 96.9%** at the cost of valid stops (`63.6% → 47.2%`, `51.3%`
  timeouts, omitted precision `46.2%`).
- **2026-12-27 · Dense spatial queries + goal skip & loaded starts.**
  Switching late concatenation to anonymous spatial queries + goal skip raised
  omitted placement in new wording **6.0% → 40.2%** (`81.6%` literal, `0` wrong
  lifts; [research/language_followup_report.md](research/language_followup_report.md)).
  Starting 25% of placements already loaded raised clean two-prompt handoffs
  from `0 → 359 / 2,560`. Note: all 2.5D pixel studies used corrective
  imitation (DAgger), not PPO; 3D PPO verification remains open.
- **2026-12-27 · 32-writer English corpus & `BGE-base`.**
  `BGE-base` + linear projection raised unseen-noun decoding **35.0% → 64.7%**
  over `BGE-small`, and diverse phrasing raised physical indirect holds
  **41.5% → 81.0%**, but messy unseen-noun placement stayed weak (`30.1%` vs.
  `81.5%` canonical literal;
  [research/language_dataset_report.md](research/language_dataset_report.md)).
- **2026-12-26 / 2026-12-27 · Drop/latency rehearsal on the 2.5D desk.**
  Rehearsing missed grips/drops + aux geometry raised forced-drop recovery
  **0 → 2,471 / 2,560** (early drops) and **37.5% → 66.8%** (halfway drops at
  equal post-drop time; [research/transfer_report.md](research/transfer_report.md),
  [research/transfer_rerun.md](research/transfer_rerun.md)).
