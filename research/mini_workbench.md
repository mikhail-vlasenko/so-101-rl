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

## Reproducing

```bash
# Run unit & smoke tests
.venv/bin/pytest -q tests/mini_workbench/

# Stage 1: train atomic multi-task policy (~98s)
.venv/bin/python -m mini_workbench.atomic --out outputs/mini_workbench/stage1 --seed 0 --updates 800

# Stage 2: run 100-run multi-seed benchmark (~2m 45s on 10 CPU workers)
.venv/bin/python -m mini_workbench.run_benchmark \
  --tasks unlock_open_pick_place double_lock_pick_place \
  --seeds 0 1 2 3 4 --steps 600000 --eval-every 24000 --workers 10 \
  --out outputs/mini_workbench/benchmark_v2

# Print tables and generate figures
.venv/bin/python -m mini_workbench.plot_results \
  outputs/mini_workbench/benchmark_v2/benchmark_results.json \
  --out outputs/mini_workbench/benchmark_v2/plots
```
