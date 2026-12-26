# Mini-Workbench: Compositional Sparse-Reward Exploration Testbed

A fast, vectorized 2D continuous-action workbench (`mini_workbench/`) built to
separate **Discovery**, **Credit Assignment (Conversion)**, and **Retention**
when transferring an atomic multi-task manipulation policy to unseen multi-step
tasks with terminal-success-only sparse rewards.

- **Throughput:** ~1.45M continuous env steps/sec in pure NumPy on 12 ARM64 CPU
  cores (M4 Pro VM).
- **Turnaround:** Stage 1 multi-task pretraining takes ~98 s (4.1M steps); a
  full **100-run** Stage 2 study (5 seeds × 10 methods × 2 tasks × 600k steps =
  60M continuous env steps) finishes in **2m 45s** across 10 workers.
- **No memory conflation:** Full Markovian scene state (`OBS_DIM = 25`), so
  every prerequisite leaves a visible persistent mark in the current observation
  and policies are feedforward MLPs.

## Environment and Two-Stage Setup

The 2D continuous workspace (`action = (dx, dy, grip_cmd) in [-1, 1]^3`) has
crisp, state-changing interactive primitives:

- **Switch A** (edge-triggered toggle): unlocks the drawer on locked tasks.
- **Drawer** (continuous slide `d in [0, 1]`): requires approaching the handle
  with an open gripper, closing to grasp, and pulling back; physically resists
  when locked (`d <= 0.06`). Conceals **Switch B** and (on retrieval tasks) the
  **Block** (`obs` masked to zero until `d >= 0.55`).
- **Hidden Switch B** (inside drawer): visible and toggleable only once open.
- **Block & Goal Tray**: grasping requires closing an open gripper near the
  block; scoring requires releasing the block inside the tray (a held block
  cannot score).
- **Button C** & **Slider**: reversible state-changing interactables that act as
  valid atomic skills in Stage 1 and curiosity distractors on tasks that do not
  require them.

### Stage 1 — Atomic "Common Sense" Pretraining

One shared continuous MLP policy (`mini_workbench/atomic.py`, `hidden=192`,
per-skill advantage normalization, goal-maintenance episodes of 28 ticks) trained
simultaneously on all 8 atomic skills for 800 PPO updates (4.10M continuous
steps, 98.5 s):

| Atomic skill | 16-tick deterministic success (128 starts) |
|---|---:|
| `flip_switch_a` | 96.9% |
| `open_drawer` | 100.0% |
| `close_drawer` | 99.2% |
| `flip_switch_b` | 81.3% |
| `pick_block` (tabletop + open drawer) | 94.5% |
| `place_in_tray` | 100.0% |
| `toggle_button_c` | 71.9% |
| `slide_bar` | 97.7% |
| **Mean across 8 skills** | **92.7%** |

### Stage 2 — Unseen Sparse Compositional Tasks

In Stage 2, the only external reward is `+1.0` on terminal task completion
(zero shaping, zero milestones). Transferred agents select among the 8 Stage 1
continuous skills every 16 continuous ticks (`SkillMacroEnv`), compared against
a from-scratch continuous PPO control (`scratch_ppo`) at identical continuous
step budgets (600k steps/seed, seeds 0–4, 64 held-out eval starts).

| Unseen compositional task | Causal chain | Episode budget | Oracle skill composition | Uniform random skill-prior discovery |
|---|---|---:|---:|---:|
| `unlock_open_pick_place` (4-step) | `flip_switch_a → open_drawer → pick_block → place_in_tray` | 96 ticks (6 macros) | **100.0%** (128/128) | **0.320%** (16/5,000 eps) |
| `double_lock_pick_place` (5-step) | `flip_switch_a → slide_bar → open_drawer → pick_block → place_in_tray` | 112 ticks (7 macros) | **100.0%** (128/128) | **0.015%** (3/20,000 eps) |

*(The environment also provides `open_and_flip` [2-step, 98.4% oracle, 12.9%
random prior] and `unlock_open_flip` [3-step, 98.4% oracle, 1.48% random prior].)*

## Multi-Seed Stage 2 Results (`research/mini_workbench_v2.csv`)

All curiosity bonuses operate strictly on raw `obs` (no milestone labels or
task IDs). `Disc.` = seeds reaching ≥1 training completion; `Med. 1st Win` =
median continuous steps to first completion (discovered seeds); `Conv. ≥80%` =
seeds reaching ≥80% greedy eval; `Med. ΔSteps→80%` and `Med. Wins→80%` = median
steps after discovery and cumulative training wins required to cross 80% eval;
`Collapses` = seeds peaking ≥80% that fall below 50% or drop ≥25% on the last 3
evals; `Late Distractor` = fraction of final-quarter eval macro-steps invoking
task-irrelevant distractor skills; `Late Intr.` = final-quarter mean intrinsic
bonus per macro-step.

### Task 1: `unlock_open_pick_place` (4-step, 5 seeds, 600k continuous steps)

| Method | Disc. | Med. 1st Win | Conv. ≥80% | Med. ΔSteps→80% | Med. Wins→80% | Peak | Final (last 3) | Collapses | Late Distractor | Late Intr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO (no Stage 1) | 0/5 | — | 0/5 | — | — | 0.00 | 0.00 | 0/5 | 0.0% | 0.0000 |
| PPO (plain transfer) | 5/5 | 25k | 5/5 | 43k | 8 | 1.00 | 1.00 | 0/5 | 0.0% | 0.0000 |
| PPO + RND (batch-norm) | 5/5 | 25k | 5/5 | 40k | 21 | 1.00 | 0.94 | 0/5 | 13.3% | 0.0553 |
| PPO + RND (decaying) | 5/5 | 24k | 5/5 | 25k | 5 | 1.00 | 1.00 | 0/5 | 0.0% | 0.0001 |
| PPO + Episodic (RE3) | 5/5 | 9k | 5/5 | 37k | 26 | 1.00 | 0.87 | 2/5 | 20.7% | 0.1116 |
| PPO + SIL (success replay) | 5/5 | 25k | 5/5 | 43k | 29 | 1.00 | 0.93 | 1/5 | 0.0% | 0.0000 |
| PPO + RND + SIL | 5/5 | 24k | 5/5 | 37k | 31 | 1.00 | 1.00 | 0/5 | 0.0% | 0.0001 |
| Off-policy SAC (uniform) | 3/5 | 21k | 2/5 | 81k | 140 | 0.40 | 0.40 | 0/5 | 23.4% | 0.0000 |
| Off-policy SAC + RND | 5/5 | 27k | 5/5 | 69k | 202 | 1.00 | 1.00 | 0/5 | 1.7% | 0.0009 |
| Off-policy SAC + RND + SucReplay | 5/5 | 27k | 5/5 | 43k | 75 | 1.00 | 1.00 | 0/5 | 4.2% | 0.0012 |

### Task 2: `double_lock_pick_place` (5-step, 5 seeds, 600k continuous steps)

| Method | Disc. | Med. 1st Win | Conv. ≥80% | Med. ΔSteps→80% | Med. Wins→80% | Peak | Final (last 3) | Collapses | Late Distractor | Late Intr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO (no Stage 1) | 0/5 | — | 0/5 | — | — | 0.00 | 0.00 | 0/5 | 0.0% | 0.0000 |
| PPO (plain transfer) | 3/5 | 108k | 1/5 | 47k | 16 | 0.35 | 0.20 | 0/5 | 28.6% | 0.0000 |
| PPO + RND (batch-norm) | 5/5 | 50k | 5/5 | 45k | 36 | 1.00 | 0.96 | 0/5 | 5.8% | 0.0516 |
| PPO + RND (decaying) | 5/5 | 65k | 5/5 | 31k | 25 | 1.00 | 1.00 | 0/5 | 0.0% | 0.0001 |
| PPO + Episodic (RE3) | 5/5 | 43k | 5/5 | 31k | 6 | 1.00 | 0.80 | 1/5 | 2.9% | 0.1072 |
| PPO + SIL (success replay) | 3/5 | 108k | 3/5 | 64k | 5 | 0.60 | 0.54 | 1/5 | 23.2% | 0.0000 |
| PPO + RND + SIL | 5/5 | 65k | 5/5 | 31k | 30 | 1.00 | 0.93 | 1/5 | 0.0% | 0.0001 |
| Off-policy SAC (uniform) | 0/5 | — | 0/5 | — | — | 0.00 | 0.00 | 0/5 | 33.5% | 0.0000 |
| Off-policy SAC + RND | 1/5 | 10k | 1/5 | 134k | 129 | 0.20 | 0.20 | 0/5 | 22.0% | 0.0018 |
| Off-policy SAC + RND + SucReplay | 1/5 | 10k | 1/5 | 86k | 105 | 0.20 | 0.20 | 0/5 | 22.1% | 0.0018 |

## Key Findings

1. **Stage 1 atomic "common sense" is decisive.** From-scratch continuous PPO
   scored **0/5 discovery** on both tasks in 600k continuous steps, whereas the
   transferred Stage 1 policy enabled 5/5 (1.00 eval) completion on both chains.
2. **Discovery and Credit Assignment are genuinely distinct bottlenecks.**
   On 5-step `double_lock_pick_place`, `PPO` and `PPO + SIL` shared identical
   Discovery (**3/5 seeds**, median 108k steps). Plain `PPO` **discarded rare
   wins on 2 of those 3 seeds** (converting only 1/5, final 0.20), whereas
   `PPO + SIL` **converted all 3/3 discovered seeds** (median just **5 wins**
   to cross 80% eval) — yet still could not solve the 2/5 seeds that never
   discovered a completion. Conversely, curiosity solved Discovery (**5/5** on
   both tasks, cutting 5-step median 1st win from 108k to 43k–65k).
3. **Decaying RND beats non-decaying curiosity on Retention and Distractor
   Resistance.**
   - **`PPO + RND (decaying)`** (normalized by initial running RMS without
     per-batch re-centering) decayed its bonus >300× (`0.066 → 0.0001`),
     solving **10/10 seeds across both tasks** with **1.00 final eval**,
     **0/10 collapses**, and **0.0% late distractor usage**.
   - **`PPO + RND (batch-norm)`** reproduced the SO-101 failure mode: its bonus
     stayed flat (`~0.055` forever), required more wins to convert (`21` vs `5`
     on 4-step; `36` vs `25` on 5-step), and caused persistent distractor
     detours (`13.3%` on 4-step, `5.8%` on 5-step) and lower final accuracy
     (`0.94` / `0.96`).
   - **`PPO + Episodic (RE3)`** achieved the **fastest Discovery** on both
     tasks (`9k` on 4-step, `43k` on 5-step) because within-episode k-NN
     directly encourages chaining distinct state-changing skills, **but** its
     per-episode bonus never decays (`~0.11` forever), leading to **20.7% late
     distractor reward-hacking** on 4-step and **3/10 total retention
     collapses** across the two tasks. Annealing or gating episodic novelty
     after conversion is a clear follow-up.
4. **Off-policy Discrete SAC: strong on 4-step once entropy is bounded, weak on
   5-step Discovery.**
   - In an earlier pilot (`target_entropy_ratio = 0.65`, uncapped `alpha <= 1.0`),
     Discrete SAC suffered **7/10 retention collapses** on 4-step because auto-`alpha`
     ramped toward `1.0` after solving the task, overpowering the `+1.0` sparse
     reward. Bounding `alpha in [0.015, 0.08]` (`target_entropy_ratio = 0.30`)
     eliminated those collapses (`0/10`), giving **5/5 (1.00 final)** for both
     `SAC + RND` and `SAC + RND + SucReplay` on 4-step — with success-boosted
     replay cutting conversion steps by 38% (`43k` vs `69k`) and required wins
     by 63% (`75` vs `202`).
   - On 5-step `double_lock_pick_place`, however, off-policy `SAC + RND` only
     discovered **1/5 seeds** (vs **5/5** for `PPO + RND`), because folding
     unnormalized `r_int` into the single Q-network with low-entropy greedy
     updates caused premature exploitation of early novelty pockets (`22%`
     distractor rate) before reaching the 5-step frontier.
5. **Unclipped SIL late-training stability.** Combining `PPO + RND + SIL`
   reached 5/5 discovery and 5/5 conversion on both tasks, but 1/5 seeds on
   5-step dipped transiently late in training (final `0.93` vs `1.00` for
   `PPO + RND`). Gating SIL off once rolling success exceeds a threshold or
   clipping SIL ratios is worth testing if SIL is paired with decaying RND on
   harder tasks.

## Randomized Fixture Layouts (Both Stages, `research/mini_workbench_rand_v1.csv`)

To test whether global Decaying RND degrades when every episode presents a brand-new
workbench geometry (mirroring moved cabinets/trays on SO-101), we randomized all five
fixture mounts per episode across collision-free zones (`OBS_DIM = 31`, adding Switch A,
Button C, and Tray coordinates) in **both** Stage 1 and Stage 2, and added two hybrid
bonuses designed for randomized scenes:

- **`ppo_episodic_gated` (Success-Gated RE3):** multiplies within-episode RE3 novelty by
  `clip(1 - rolling_train_sr / 0.50, 0, 1)` so it keeps RE3's fast layout-invariant
  discovery and smoothly shuts off once the task starts converting.
- **`ppo_noveld` (Decaying NovelD):** `max(0, norm_rnd(s') - 0.6 * norm_rnd(s)) * ep_novelty(s')`,
  subtracting static per-episode layout error while preserving decaying interaction spikes.

**Stage 1 randomized pretraining** (`hidden=256`, `LayerNorm` trunk + per-skill output
readout, `slide_bar` release rule, 900 updates / 4.61M steps, 144.4 s): **84.5% mean**
16-tick atomic success (`flip_switch_a` 94.5%, `open_drawer` 96.1%, `close_drawer` 95.3%,
`pick_block` 91.4%, `place_in_tray` 89.1%, `flip_switch_b` 81.3%, `slide_bar` 78.9%,
`toggle_button_c` 49.2%). Open-loop 1-shot oracle composition: **85.9%** on 4-step
(random prior **0.440%**, 22/5,000 eps) and **65.6%** on 5-step (random prior **0.065%**,
13/20,000 eps).

### Randomized Task 1: `unlock_open_pick_place` (4-step, 5 seeds, 600k steps)

| Method | Disc. | Med. 1st Win | Conv. ≥80% | Med. ΔSteps→80% | Med. Wins→80% | Peak | Final (last 3) | Late Distractor | Late Intr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO (no Stage 1) | 0/5 | — | 0/5 | — | — | 0.00 | 0.00 | 0.0% | 0.0000 |
| PPO (plain transfer) | 5/5 | 101k | 5/5 | 97k | 71 | 0.83 | 0.83 | 0.0% | 0.0000 |
| PPO + SIL (success replay) | 5/5 | 101k | 5/5 | 55k | 39 | 0.83 | 0.83 | 0.0% | 0.0000 |
| PPO + RND (decaying) | 5/5 | 27k | 5/5 | 46k | 85 | 0.83 | 0.83 | 0.0% | 0.0017 |
| PPO + RND (batch-norm) | 5/5 | 27k | 5/5 | 48k | 78 | 0.85 | 0.81 | 5.1% | 0.0521 |
| PPO + Episodic (RE3) | 5/5 | 31k | 5/5 | 97k | 393 | 0.84 | 0.83 | 1.0% | 0.0984 |
| **PPO + Gated RE3** | **5/5** | **31k** | **5/5** | **58k** | **151** | **0.83** | **0.83** | **0.0%** | **0.0000** |
| **PPO + Decaying NovelD** | **5/5** | **21k** | **5/5** | **41k** | **39** | **0.83** | **0.82** | **0.0%** | **0.0010** |
| PPO + RND + SIL | 5/5 | 27k | 5/5 | 45k | 78 | 0.83 | 0.83 | 0.0% | 0.0018 |
| Off-policy SAC + RND + SucReplay | 5/5 | 21k | 4/5 | 70k | 214 | 0.79 | 0.78 | 7.2% | 0.0040 |

### Randomized Task 2: `double_lock_pick_place` (5-step, 5 seeds, 600k steps; solved gate ≥55% given 65.6% open-loop oracle)

| Method | Disc. | Med. 1st Win | Solved ≥55% | Med. ΔSteps→55% | Peak | Final (last 3) | Late Distractor | Late Intr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO (no Stage 1) | 0/5 | — | 0/5 | — | 0.00 | 0.00 | 0.0% | 0.0000 |
| PPO (plain transfer) | 2/5 | 306k | 1/5 | 324k | 0.14 | 0.14 | 43.8% | 0.0000 |
| PPO + SIL (success replay) | 2/5 | 306k | 1/5 | 62k | 0.22 | 0.16 | 41.4% | 0.0000 |
| PPO + RND (decaying) | 5/5 | 42k | 5/5 | 38k | 0.70 | 0.66 | 0.6% | 0.0023 |
| PPO + RND (batch-norm) | 5/5 | 42k | 5/5 | 65k | 0.68 | 0.64 | 5.1% | 0.0513 |
| PPO + Episodic (RE3) | 5/5 | 28k | 5/5 | 81k | 0.69 | 0.65 | 4.1% | 0.0908 |
| **PPO + Gated RE3** | **5/5** | **28k** | **5/5** | **90k** | **0.70** | **0.68** | **0.2%** | **0.0000** |
| PPO + Decaying NovelD | 5/5 | 46k | 5/5 | 52k | 0.68 | 0.65 | 1.4% | 0.0014 |
| PPO + RND + SIL | 5/5 | 42k | 5/5 | 55k | 0.68 | 0.66 | 0.5% | 0.0023 |
| Off-policy SAC + RND + SucReplay | 2/5 | 131k | 1/5 | 219k | 0.22 | 0.21 | 26.5% | 0.0042 |

### Randomized-Layout Findings

1. **Global Decaying RND survived 10-dim pose randomization.** Its late residual bonus
   settled ~15–20× higher than on fixed layouts (`0.0017–0.0023` vs. `0.0001`), yet still
   decayed cleanly enough to solve **5/5** on both randomized chains (`0.0–0.6%` late
   distractors, `3.7×`–`7.3×` faster discovery than plain PPO).
2. **Success-Gated RE3 fixed ungated RE3 cleanly.** Keeping the exact same fastest 5-step
   discovery (`28k`), gating RE3 by rolling success shut the bonus completely off to
   `0.0000`, achieved the **highest 5-step final eval (`0.68`, beating the 65.6% open-loop
   oracle via closed-loop retries)**, cut 4-step conversion wins by 62% (`151` vs. `393`),
   and cut 5-step late distractors 20× (`0.2%` vs. `4.1%`).
3. **Decaying NovelD lowered the randomized-layout residual floor** (`0.0010–0.0014`) and
   matched or beat plain RND on 4-step discovery (`21k`) and conversion (`41k`, `39` wins).
4. **SIL accelerated randomized conversion sharply when discovery succeeded** (`55k` vs.
   `97k` on 4-step; `62k` vs. `324k` on 5-step), while `RND (batch-norm)` again kept a
   flat `~0.052` bonus with `5.1%` late distractors on both chains.

## Flat End-to-End Continuous Transfer (`research/mini_workbench_flat_v1.csv`)

To remove the discrete skill router completely and match SO-101's command-conditioned
Workbench policy, `mini_workbench/flat_transfer.py` trains ONE flat continuous MLP
(`obs + task_one_hot[9] → (dx, dy, grip)`, `hidden=128`, 2 hidden layers with
`LayerNorm`) on slots `0..7` in Stage 1 (**92.6% mean** 24-tick success, 86.6 s) while
keeping slot `8` strictly zero-initialized. In Stage 2, slot `8` is activated and **all
weights** are fine-tuned end-to-end with `AR(1) ρ = 0.70` exploration and KL-adaptive LR
(5 seeds × 9 methods × 2 tasks × 1.6M continuous steps = 90 runs, 144M steps).

- **2-step `open_and_flip`:** `scratch_ppo` 2/5 (0.40) vs. `transfer_ppo` 4/5 (0.80);
  `scratch_rnd` 4/5 (0.80) vs. `transfer_rnd` / `transfer_rnd_bn_gated` / `transfer_re3_gated`
  / `transfer_rnd_sil` all **5/5 (1.00 final)**.
- **3-step `unlock_open_flip`:**
  - `scratch_ppo`: **0/5** (0.00) · `scratch_rnd`: **2/5** (0.40, 888k 1st win) · `scratch_rnd_bn`: **5/5** discovered (745k) but **0/5** converted (0.02 final).
  - `transfer_ppo`: **1/5** discovered (1.41M), **0/5** converted (0.03 final).
  - `transfer_rnd`: **4/5** discovered (706k), **3/5** converted (0.46 final, 1 collapse) — fixed-scale RND updated on 100% of ticks (4,096 frames/update) over-decayed to `0.0000` before 3-step discovery; adding SIL (`transfer_rnd_sil`) removed the collapse (0.57 final).
  - `transfer_rnd_bn`: **5/5** discovered (**127k**), **5/5** converted (**0.95** final, mild late wobble from non-decaying bonus).
  - **`transfer_rnd_bn_gated`** (BN-RND × `clip(1 - rolling_sr / 0.50, 0, 1)`): **5/5** discovered (**127k**, **5.9× faster** than `scratch_rnd_bn`), **5/5** converted, **1.00 final** on every seed (**10/10 = 1.00** across both tasks, **0 collapses**).

## Flat 3-Step & 4-Step Exploration & Curricula (`research/mini_workbench_flat_explore_v1.csv`)

Comparing five bitter-lesson-pilled mechanisms on flat continuous 3-step
`unlock_open_flip` and 4-step `unlock_open_pick_place` (5 seeds × 2.0M steps):

- **`transfer_rnd_bn_gated`:** **10/10 = 1.00** (0 collapses), fastest discovery (**130k** / **250k**), median ≥80% at **401k** / **721k**.
- **`transfer_rnd_slow`** (Burda-style `update_proportion = 0.0625`): **10/10 = 1.00** (0 collapses); slower discovery (302k / 404k) but fastest 4-step post-discovery conversion (+177k → **643k** total) because early-state bonuses decayed before discovery.
- **`transfer_rnd_bn_gated_sil`:** **10/10 = 1.00** (0 collapses); matched Slow-Fit RND on 4-step speed (**643k**) while preserving 250k discovery.
- **`transfer_go_explore`** (raw-RND novel-state reset archive): **3/5** (0.60) on 3-step and **0/5** (0.00, 2/5 discovered at 1.59M) on 4-step — distractor combinations polluted the continuous archive and shifted PPO's on-policy visitation distribution.
- **`transfer_jumpstart_sil`** (frozen Stage-1 random-chunk prefix + SIL): **5/5** (1.00) on 3-step, **4/5** converted (**0.93** final) on 4-step; halving on-policy actor ticks slowed conversion (483k / 803k).

## Replacing Opaque One-Hot Goal Vectors (`research/mini_workbench_goal_reps_v1.csv`)

`mini_workbench/goal_transfer.py` compares five goal representations inside one
flat continuous network (`hidden=128`) under identical `Gated BN-RND` Stage 2
fine-tuning (5 seeds × 1.6M steps, 50 runs):

- **`goal_contrastive`** (self-supervised InfoNCE temporal-distance encoder `φ(s)` trained on Stage 1 transitions + HER; conditioned on `normalize(φ(g) − φ(s))` from 1 solved snapshot): lowest Stage 1 atomic score (54.6%) yet **#1 in Stage 2 by a wide margin** — **89% zero-shot step-1 unlock at `t=0`**, **10.4× faster** 4-step discovery (**24k** vs. 250k), and **4.4–4.9× faster** solve to ≥80% (**82k** / **164k** vs. 401k / 721k; **10/10 = 1.00**).
- **`goal_obs`** (single solved snapshot `g` + HER): Stage 1 74.4% (nuisance ambiguity), Stage 2 **10/10 = 1.00** at **82k** / **324k** (2k / 97k discovery).
- **`goal_exemplar`** (`[mean(G) − obs, std(G)]` over 16 solved snapshots, zero masks, no HER): Stage 1 **93.7%** (min 83.6%), Stage 2 **10/10 = 1.00** at **242k** / **483k** (1.5–1.7× faster than `onehot`).
- **`onehot`** (zero-init slot 8 control): Stage 1 92.6%, Stage 2 **10/10 = 1.00** at **401k** / **721k** (130k / 250k discovery).
- **`goal_substate`** (sparse mask/delta on terminal predicate only, e.g., `block_in_tray=1`): **#1 in Stage 1 (96.8%)** yet **last in Stage 2** (**3/5 = 0.60** on 3-step at 803k; **5/5** on 4-step at **881k**) — a terminal-only mask triggered a myopic Stage 1 attractor (`dist_tray = 0.31` at `t=0`, flying straight to the empty tray and resisting prerequisite exploration).

## Reproducing

```bash
# Run unit & smoke tests
.venv/bin/pytest -q tests/mini_workbench/

# Stage 1 (fixed layout, ~98s)
.venv/bin/python -m mini_workbench.atomic --out outputs/mini_workbench/stage1 --seed 0 --updates 800

# Stage 1 (randomized fixture layouts, ~144s)
.venv/bin/python -m mini_workbench.atomic --out outputs/mini_workbench/stage1_rand --seed 0 --hidden 256 --updates 900 --randomize-layout

# Stage 2: run 100-run fixed-layout benchmark (~2m 45s on 10 CPU workers)
.venv/bin/python -m mini_workbench.run_benchmark \
  --tasks unlock_open_pick_place double_lock_pick_place \
  --seeds 0 1 2 3 4 --steps 600000 --eval-every 24000 --workers 10 \
  --out outputs/mini_workbench/benchmark_v2

# Stage 2: run 100-run randomized-layout benchmark (~2m 45s on 10 CPU workers)
.venv/bin/python -m mini_workbench.run_benchmark \
  --atomic-ckpt outputs/mini_workbench/stage1_rand/atomic_policy.pt --randomize-layout \
  --tasks unlock_open_pick_place double_lock_pick_place \
  --methods scratch_ppo ppo ppo_sil ppo_rnd ppo_rnd_batchnorm ppo_episodic ppo_episodic_gated ppo_noveld ppo_rnd_sil sac_rnd_suc \
  --seeds 0 1 2 3 4 --steps 600000 --eval-every 24000 --workers 10 \
  --out outputs/mini_workbench/benchmark_rand_v1

# Print tables and generate figures + HTML explainer
.venv/bin/python -m mini_workbench.plot_results \
  outputs/mini_workbench/benchmark_rand_v1/benchmark_results.json \
  --out outputs/mini_workbench/benchmark_rand_v1/plots
.venv/bin/python -m mini_workbench.build_explainer
```
