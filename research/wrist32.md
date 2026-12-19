# A first wrist-only lift on the RTX 4090

**The close-start lift learned quickly. Fresh images did not improve
recovery from a displacement.** The final policy held 1,022 of 1,024 unseen
starts. Even one identical image repeated for every world yielded 1,011
holds. The initial weights scored zero.

The single scratch run on 2026-12-19 completed 749 updates and 36,814,848
transitions in **599.17 s** (61,443 transitions/s), plus 4.03 s startup
with cached kernels. The first minute already saturated this task. There
was a dip near minute eight. All comparisons below use the final weights.

| Training minute, rounded | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out sustained lift, % | 0 | 100 | 100 | 100 | 100 | 99.9 | 99.4 | 99.5 | 89.6 | 99.9 | 99.8 |

On unshifted starts, 98.7% succeeded on their first attempt, 0.7% had
a drop and mean table sliding was 3.64 mm. **30.9% contacted the table
with the arm or jaws** at least once. This reached 99.6% with the constant
frame, which also more than doubled mean sliding to 7.93 mm. One of the
1,024 live trials encountered a solver iteration limit. No capacity
overflow was detected. These are simulation results on a narrow spawn
distribution without a penalty for pressing the jaws into the table.

### Visual correction

Apply ±x displacement along the jaw opening after one or three decisions.
Each row reports hold percentages on the same eligible starts across all
four conditions. The last column is the extra advantage of fresh video
on shifted trials, in percentage points with one paired standard error.

| Shift | Time | Pairs | Original live | Original frozen | Shift live | Shift frozen | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| ±14 mm | 67 ms | 993 | 99.8 | 98.1 | 39.9 | 56.3 | −18.1 ± 1.5 |
| ±7 mm | 67 ms | 1,012 | 99.8 | 98.1 | 98.3 | 96.6 | 0.0 ± 0.6 |
| ±14 mm | 200 ms | 543 | 100 | 100 | 48.6 | 61.3 | −12.7 ± 2.1 |

The early 14 mm shift showed a strong direction effect. Live video succeeded
on 33/481 negative shifts and 363/512 positive shifts. Frozen succeeded on
67/481 and 492/512. The projected gripper correction reached only +1.63 mm
by the third post-shift decision, then reversed. Contact can also move the
gripper, so later motion is hard to interpret. Live video did reduce sliding
after this shift from 27.2 to 16.8 mm. Both shift sizes test poses outside
the training range on some starts. The paired estimates describe a single
trained policy and do not capture training-seed variability.

CPU 3.5 and 4.2 each retained 128/128 recorded unshifted lifts through
the end. Median final sponge displacement vs Warp was 0.69 mm and 0.007 mm
respectively, with maxima of 15.63 mm and 3.14 mm. These replays do not
establish physics parity on failed reaches, new scenes or hardware.

## Reproduce

Run from the repository root in the existing Python 3.12 `mujoco_env`.
Use the isolated [Warp overlay](warp-bench.md#reproduce) for training and
evaluation. The overlay is already installed on the benchmark host.
Training refuses to overwrite an existing run. Choose a new name to
repeat the run. The saved run is `outputs/wrist/lift32`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_RUN=outputs/wrist/repeat
conda run --no-capture-output -n mujoco_env python -m pytest -v tests/env/review_wrist_geometry.py
conda run --no-capture-output -n mujoco_env python -u -m research.train_wrist --run "$WRIST_RUN"
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN"
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN" wrist.shift_tick=1
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN" wrist.shift_tick=1 wrist.shift_m=0.007
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
unset PYTHONPATH
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_env python -m research.wrist_video --folder "$WRIST_RUN/eval1"
```

Hydra overrides follow the run directory, e.g. `wrist.seconds=60`.
Use the same scene, lift configuration and calibration for training and
evaluation. CUDA contact ordering and the wall-clock cutoff can change
results even at the same seed. The wrist weights are standalone Torch state
dicts. They do not load into the legacy SB3 rollout stack.

## What the experiment measures

- One transition is one 15 Hz policy decision and ten 150 Hz physics
  substeps. Each synchronized batch contains 1,024 worlds × 48 decisions.
  The clock includes randomized resets, inference, servo processing,
  physics, rendering, scoring, GAE, four PPO epochs and periodic saves.
  It starts after setup, warm-up, graph capture and saving initial weights.
  Each batch finishes before beginning the next one. The loop reserves its
  longest observed iteration at the end of the budget.
- The fitted SO-101 lift scene, command quantization, calibrated raw
  limits, compliance and servo profile are retained. The isolated Warp
  input model selects primitive box pairs in 4.2 with multi-contact CCD on.
  A reset samples a precomputed bank of 512 arm poses and their calibrated
  raw commands. A separate seed generates the evaluation bank. Each world
  independently samples a flat sponge at x = 218 ± 7 mm, y = 0 ± 14 mm,
  yaw = 1.52 ± 0.08 rad. The open jaws start just above it. Geometry,
  friction, lighting and latency are fixed.
- The actor gets a single 32 × 32 RGB frame, six joint angles, velocities,
  previous actions and limited target errors. Three stride-two convolutions
  retain a 4 × 4 feature grid before projection. Only the critic sees
  relative and absolute sponge pose features, contact state, progress and
  time. There is no demonstration data or pretrained network.
- The only active camera is attached to the fixed gripper. MuJoCo Warp
  renders visual geoms and the table after forward kinematics. Camera
  stand-ins, collision proxies and marker sites are excluded. The 90°
  vertical field of view and shifted virtual mount are uncalibrated.
  The overview in the video is an offline render from recorded poses.
- Training pays for proximity, a loaded opposing pinch, and airborne
  height during that pinch, with an effort cost and a one-time bonus for
  six consecutive high samples. The sponge center must be at least 100 mm
  above the table, with both jaws loading opposite faces, gripper distance
  under 50 mm and no supporting table contact. The episode continues after
  success. The stricter evaluation requires 60 consecutive physics samples
  meeting the same conditions (0.4 seconds).
- First-attempt success requires a continuous hold before releasing the
  first pinch that lasted at least one full control interval. A drop is a
  full interval without a loaded pinch after reaching the height threshold.
  Sliding sums planar movement on control ticks ending in table contact,
  subtracting the imposed shift. Final retention means meeting the hold
  criterion throughout the last 0.4 seconds.
- Evaluation uses mean actions on identical held-out starts. Fresh video
  and a frame frozen immediately before the intervention both keep joint
  feedback live. Both are repeated without a shift. Exclude a start from
  all four cells if the arm has touched the sponge by the intervention or
  overlaps its new pose. The interaction is the live advantage with shift
  minus the live advantage without shift. Project gripper displacement onto
  the shift direction and subtract the same unshifted difference. A separate
  control supplies one identical initial frame to every world at every tick.
- `train.jsonl` contains per-update stochastic training results. The
  `eval1/metrics.json` history evaluates the initial weights, approximately
  minute-spaced checkpoints and the final weights on the same held-out
  starts. CPU replay uses the first 128 starts with their recorded motor
  setpoints. It measures open-loop physics sensitivity only.
