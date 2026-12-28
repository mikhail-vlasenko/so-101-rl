# Brief: Frozen Wrist Policy Rollout on `ArmLoop`, Dry-Run Parity & Advisory `p_done` UI

**Base revision:** `9c485a8` on `master`.
**Workspace:** Create a dedicated git worktree branched from `HEAD` (e.g. `git worktree add -b codex/frozen-wrist-rollout .worktrees/frozen-wrist-rollout HEAD`) and do all work there. Do not touch the main checkout.

## Context

Our 3D wrist-only policies now reach **83.6% Full DR** (`93.4%` nominal) on `lift` (`no-easy-rnd`) and **100.0% (256/256)** on `drawer`, with a lightweight auxiliary **`p_done`** head (`96–98%` precision on Full-DR lift, `100%` on drawer). Commit `9c485a8` also added dense language-conditioned multi-task policies (`interactions_dense` / `chains_sparse`, `goal_dim > 0`, `SpatialQueries + skip`).

Right now, `AGENTS.md` notes that wrist `.pt` weights are simulation-only and no policy execution is exposed on hardware, and `TODO.md` (*Before frozen hardware evaluation*) calls for:
> *"Implement a frozen wrist rollout on ArmLoop with synchronized RGB and encoder inputs. Bind the checkpoint to its nominal drive fit and verify gains, speed, acceleration, torque limits, calibration and timing before enabling torque. Replay saved actions against Warp in dry-run mode and check raw packets, observations and recovery before panel registration."*

We want to build and thoroughly dry-run verify this **real-arm deployment pipeline** now (no physical robot or GPU required during development), so the moment the HiWonder wrist camera is mounted on the SO-101 we can safely run frozen checkpoints from `panel/`.

## Core Contracts & Safety Rules

Read these files first and follow their contracts strictly:
- `real/rollout/rollout_common.py` (`ArmLoop` — **must** build on `ArmLoop`; never reimplement per-tick command shaping or parking ramps).
- `real/rollout/frame_bus.py` (camera capture & timestamp fan-out).
- `real/twin/constants.py` (`DRIVE_SESSION`, servo speed/accel/torque/protection defaults, rest pose).
- `src/control/units.py` (single source of truth for action → rad → servo-raw clamping).
- `src/policy/checkpoint.py`, `src/policy/model.py`, `src/policy/instruction.py` (`load_policy`, `Episode`, `policy_rgb`, `encode_goals`).
- `src/sim/env.py` (`observe()` 24-D motor feedback layout: `(q - origin) * ANGLE_SCALE`, `qvel * 0.25`, `prev_action`, `(target - q) * ERROR_SCALE`, plus optional goal vector `z`).
- `panel/registry.py` (`validate_registry()`, explicit `ScriptSpec` registration).

**Safety invariants:**
1. **Dry-run by default:** Never enable servo torque unless an explicit `--live` / `--enable-torque` flag is passed AND every preflight check passes.
2. **`p_done` is strictly advisory:** Log `actor.done_prob` and causal streak crossings (`done_threshold`, `done_streak`) and display a live status indicator in `panel/`, **never** cutting torque, halting motion, or auto-switching prompts on `p_done`.
3. **Fail fast, fail loud:** Refuse to run if `config.yaml`'s `drive_session` does not match `real/twin/constants.py` (`DRIVE_SESSION`) unless explicitly overridden for dry-run inspection, if calibration/joint limits fail, if camera frames are stale/dropped beyond a configured timeout, or if encoder reads stall.
4. **Update `AGENTS.md` cleanly** (replacing the "no policy execution is exposed on hardware" note with the exact dry-run-by-default / preflight-gated contract) once implemented and verified.

## What to Build

### 1. Frozen Wrist Policy Runner (`real/rollout/wrist_rollout.py`)
Build on `ArmLoop` with two cleanly separated execution paths sharing the **exact same observation builder and policy inference loop**:
- **Checkpoint loading & binding:**
  - Load any saved wrist run directory (`--run`, `--checkpoint final.pt`) via `src/policy/checkpoint.py` (`load_policy`).
  - Support both single-task (`lift`/`drawer`, `goal_dim=0`) and goal-conditioned (`interactions_dense`/`chains_sparse`, `goal_dim>0`) checkpoints.
  - For goal-conditioned checkpoints, accept `--prompt "<text>"` (encoded via `src/policy/instruction.py`) and support **live mid-rollout prompt updates** (e.g., via stdin / panel control channel) **without resetting the GRU hidden state**.
  - Verify `drive_session == DRIVE_SESSION`, servo profile (`speed`, `accel`, `torque`, `protection_current`, `overload_torque`), calibration range check, and expected camera resolution / `input_mode` (`area2` vs. `native`) before enabling torque.
- **Exact sim-to-real observation parity:**
  - Share or mirror `LiftEnv.observe()`'s 24-D motor vector (`(q - origin) * ANGLE_SCALE`, `qvel * 0.25`, `prev_action`, `(target - q) * ERROR_SCALE`) and `policy_rgb` square crop + area reduction. Pin this parity with a unit test against `src/sim/env.py` constants (`ANGLE_SCALE`, `ERROR_SCALE`, `arm_low`).
  - Handle synchronized wrist RGB + encoder reads with freshness/drop monitoring (recording frame age, encoder age, inference latency, and dropped-frame count per tick).
  - Support optional observation-only recovery or clean `real_rest` parking ramp on stop / SIGINT / timeout / fault.
- **Advisory `p_done` telemetry & structured logging:**
  - Stream per-tick JSONL logs (`tick`, `t_wall`, `frame_age_ms`, `encoder_age_ms`, `infer_ms`, `q`, `target`, `action`, `done_prob`, `done_fired`, `prompt`) into an ignored run-log directory under `outputs/real_rollouts/`.
  - Emit a clean machine-readable status line so `panel/` can display a live advisory `p_done` badge/bar and active prompt without coupling control to `p_done`.

### 2. Offline Dry-Run Replay Mode (no hardware required)
- Add `--dry-run <replay_or_eval_npz>` (or synthetic/saved trajectory input) that drives the **exact same** observation-builder + `Policy.episode()` + `ArmLoop` servo-target clamping/profile code without opening a serial port or webcam.
- Verify:
  1. **Observation & action parity:** Feeding recorded frames + joint/target traces reproduces the policy's actions and `done_prob` within floating-point tolerance (`1e-5`), and clamped raw servo packets stay within calibrated limits and `max_raw_delta_per_step`.
  2. **Timing & fault guards:** Simulated stale camera frames, burst drops, mismatched `drive_session`, out-of-range calibration, and mid-rollout prompt switches all trigger the exact expected behavior (fail-fast abort + safe park, or seamless GRU-preserving prompt switch).

### 3. Control Panel Integration (`panel/`)
- Register the frozen wrist rollout in `panel/registry.py` (defaulting safely to dry-run / requiring explicit confirmation for live torque) and ensure `validate_registry()` and all existing `tests/panel/` tests pass.
- Add minimal, clean live telemetry display in the panel for advisory `p_done` (current probability + latched advisory "Done" indicator, clearly labeled advisory-only) and optional live prompt entry for goal-conditioned runs.

## Deliverables

1. Implementation under `real/rollout/` and `panel/`, plus `AGENTS.md` contract update.
2. Comprehensive CPU unit tests under `tests/real/test_wrist_rollout.py` (and `tests/panel/` updates as needed) covering:
   - Single-task (`lift`/`drawer` with `p_done`) and goal-conditioned (`interactions_dense` with `SpatialQueries + skip` + mid-rollout prompt switch preserving GRU state) dry-run rollouts.
   - Preflight rejection on mismatched `drive_session`, invalid calibration, missing prompt for `goal_dim > 0`, and stale/dropped camera frames.
   - Exact 24-D motor observation parity and `src/control/units.py` raw-clamp bounds.
   - Advisory `p_done` logging verifying that `p_done >= threshold` **never** stops the loop or alters actions.
   - `panel/registry.py` validation.
3. A short report at `research/frozen_wrist_rollout_report.md` summarizing the architecture, dry-run parity checks, and the exact checklist of remaining physical bench measurements needed once the HiWonder camera is mounted on the SO-101.
4. Commit your verified changes cleanly in your worktree before handing off (do not push unless asked).
