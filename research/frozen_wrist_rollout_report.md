# Frozen wrist rollout · 2026-12-28

**Verified on CPU only.** No arm, webcam or GPU was used. From the repository root, run
`python -m real.rollout.wrist_rollout --run RUN --dry-run trace.npz`.
Omit the trace for synthetic black frames and stationary encoder midpoints.
Both paths leave the camera and serial port closed. Logs go to
`outputs/real_rollouts/*.jsonl`. The panel exposes the runner under **Real arm → Wrist policy**.

## Inference and control

[The runner](../real/rollout/wrist_rollout.py) loads a checkpoint from its own run,
uses the saved wrist payload for gravity compensation and shares motor encoding
with `LiftEnv.observe()`. Camera input is 1920×1080 BGR, converted to RGB,
center-cropped to 1080² and area-resized to the saved sensor size. The episode
applies `policy_rgb` once. ArmLoop computes velocity in policy time, clamps raw
targets, updates the firmware profile and streams ten packets per 15 Hz tick.

Goal policies require `--prompt`. Use the canonical training phrase for bit goals.
Dense prompts use the saved BGE encoder. Prime each planned phrase with an
offline run before launch. Stdin lines and confirmed panel updates select a
preloaded phrase without resetting the GRU. Unknown replacements abort to hold.
`done_fired` marks the tick that reaches the configured streak. The Done badge
latches until a prompt change. Neither the probability nor the latch controls
motion, torque or prompt selection. A missing head displays as unavailable.

## Replay contract and evidence

Use a single episode NPZ with equal-length arrays, one row per **pre-action**
sample. Supply `rgb` as HWC uint8 or unit floats at full or saved sensor resolution
and `raw` as six encoder counts in joint order. Optional `q`, `qvel` and `target`
override the actor inputs in radians and radians/s. Packet history still starts
from the first raw pose. Optional `prompt`, `frame_age_ms`, `encoder_age_ms` and
`dropped_frames` exercise switches and faults. Include `motor`, `action`, `done_prob`
for absolute tolerance `1e-5`, or `raw_target` and `packets` for exact comparisons.
Historical evaluation clips lack synchronized raw counts and full sensor traces.

- `python -m pytest -q tests -rs` passed 1,154 tests, including the panel suite.
  The 38 skips require CUDA, offscreen rendering or tmux and zsh. The run used
  OpenCV 4.12 after 5.1 failed two existing stereo rectification tests.
- [CPU tests](../tests/real/test_wrist_rollout.py) compared four ticks each of
  lift, drawer, dense interactions and sparse chains to independent recurrent
  inference with synthetic weights and cached test vectors. Switching preserved
  GRU memory. Reversing Done logits preserved actions. The lift trace matched
  CPU Warp Drive targets exactly and profile positions within `1e-5` rad.
- Saved lift `colab-l4-lift-master-31m-s42` and legacy bit-goal
  `colab-l4-interactions-2L-s241` each ran 150 synthetic ticks. Neither had a
  Done head. A headless browser run displayed 99.8% and Done through tick four
  with a synthetic head. These checks establish software parity only.
- Fake devices exercised readback vetoes, movement during staging, stale samples,
  dropped frames, encoder stalls, partial torque enable and SIGINT. Stop and
  faults request a fresh hold. **Torque stays on.** A failed bus can prevent
  that hold. Only normal completion with `--park` requests the folded ramp.

## Bench checklist

Before powered policy trials, record the following on the actual rig.

1. Weigh bracket, camera and cable load. Measure lens pose, focus, distortion,
   field of view, crop, color and motion blur. Check jaw visibility, cable travel,
   table, fixture and folding clearance over the planned workspace.
2. Verify each servo ID, encoder zero, calibrated endpoints and supported boot
   pose. Recheck loaded compliance and repeat System ID with the measured payload.
   Compare the [nominal fit](../sysid_logs/sessions/20261219-230156-123663/settings.json)
   at seven packets with the current ten-packet stream, including braking.
3. Read back lock, position mode, gains, deadzones, speed 1500, acceleration 254,
   torque caps 667/500 (arm/gripper), current and overload. The fit records
   protection 250/25 for the gripper. Preflight provisionally requires those
   values on every motor and refuses mismatches. Check each motor independently,
   supply sag, peak current and temperature. Never relax protection to pass a check.
4. Measure exposure-to-read delay, frame gaps, skips, encoder read duration,
   sensor skew, inference and command arrival under load. Tune the provisional
   [limits](../conf/config.yaml) of 120 ms frame age/gap, 60 ms encoder age,
   one tick of skew and two skipped captures. Sequence gaps include consumer
   skips. USB capture timestamps are estimates.
5. Rehearse the stop, fresh hold, supported release and independent emergency
   stop with the workspace clear. Confirm a clear return route before opting
   into folding. Start with a short supervised tick budget.

Only `--live` with explicit `--camera INDEX --capture-delay-ms MEASURED` can
enable torque after preflight. Start supported and unpowered. Panel launches
and restarts require fresh confirmation. `--allow-drive-mismatch` is offline only.
