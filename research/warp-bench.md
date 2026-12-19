# SO-101 throughput on the local RTX 4090

Measured 2026-12-19 on a Ryzen 7 7700X (8 cores, 16 threads), RTX 4090
(24 GiB, driving the desktop), NVIDIA 615.78.08, Python 3.12.12. Working
tree based on 37f9aed with local camera mount edits. The SHA256 of
`so101/so101.xml` was `efc6df467f37e97820d233ac73c3ab7444dda8cdce70fd2759f6903554b18dbf`.

The rendering benchmark uses the fixed main camera throughout. See the
[32×32 wrist experiment](wrist32.md) for closed-loop PPO throughput and
visual correction trials. The replay timings below predate the change to
share the live servo driver with the wrist experiment.

One step is one 15 Hz control tick in one world, including ten 150 Hz
physics substeps. All rates are aggregate steps per wall-clock second.
No learner, policy inference or host image transfer is timed.

## Existing environments and matched physics

| Workload | CPU environment | CPU replay, 16 threads | GPU replay, 512 | GPU replay, 2,048 | GPU replay, 8,192 | GPU drive + physics, 8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Reach | 9,386 | 59,304 | 307,549 | 986,798 | 1,949,202 | 1,827,457 |
| Lift | 3,743 | 51,885 | 174,640 | 536,484 | 992,890 | 937,560 |
| Pick-and-place | 4,066 | 44,388 | 156,840 | 499,907 | 951,729 | 940,299 |
| Multitask | 3,968 | — | — | — | — | 728,902 |

- **CPU environment** runs the existing 32-worker SB3 SubprocVecEnv in
  MuJoCo 3.5.0 with default full randomization and shaping, Monitor, reward
  normalization, observations, rewards, IPC and automatic resets. Linux fork
  reduces worker startup cost. The median covers the last three 128-tick
  blocks of a continuous 512-tick run. Each task had 32 resets. This is the
  current collection baseline, with substantially more work than replay.
- **Matched replay** integrates the same profiled setpoints from the same
  32 seeded starts for 64 ticks. Seeds begin at 173. Uniform random actions,
  nominal sponge, no DR. CPU uses threaded MuJoCo Rollout, including its
  state output, with four timed trials after a warmup. GPU tiles the 32
  sequences across the batch and retains state on device. The measured
  GPU/CPU replay ratios at 8,192 worlds are 32.9× reach, 19.1× lift and
  21.4× pick-and-place. These compare simulator throughput, not training.
- **GPU drive** starts from actions and recomputes the six limited commands,
  gravity compliance, calibrated encoder mapping, interpolation and servo
  profile on device. Multitask runs 2,048 lift and 6,144 pick-and-place
  worlds sequentially in the same graph. These rows exclude sensing and
  rewards. Raw command traces agree exactly with the CPU on the sampled
  inputs. The drive uses double precision around integer rounding and for
  profile state. Gravity and physics use single precision.
- GPU tests capture one control tick in a CUDA graph, warm the graph once
  over the entire trace, then report the median of three synchronized runs.
  Each run includes one batch reset from device-resident initial states.
  Random start generation, trace upload, compilation and graph setup are
  outside the timer. The first cold 512-world lift smoke test took 76 s,
  including 49 s for the convex collision kernel alone. The timings are
  specific to this GPU and software stack.

## Incremental sensing cost

Each row adds one capture per tick to the same random lift physics replay.
Percentage decreases use the physics-only rate at that batch size.

| Capture | 2,048 worlds | SPS decrease | 8,192 worlds | SPS decrease |
|---|---:|---:|---:|---:|
| None | 536,484 | — | 992,890 | — |
| Live rays | 517,949 | 3.5% | 949,278 | 4.4% |
| Live and dense rays | 428,113 | 20.2% | 680,611 | 31.5% |
| RGB 16×16 | 444,777 | 17.1% | 728,244 | 26.7% |
| RGB 32×32 | 327,262 | 39.0% | 444,415 | 55.2% |
| RGB 64×64 | 180,211 | 66.4% | 207,349 | 79.1% |
| RGB 128×128 | 74,154 | 86.2% | — | — |

The point cloud uses visibility queries, without drawing an image. The GPU
projects the existing 3×3 and 9×9 grids on six faces into both calibrated
cameras, rejects back faces and out-of-frame points, refits a bounding
volume hierarchy (BVH), casts masked rays and computes visibility. Group 1
and the sponge body are excluded. At reset, 52.875 live or 528.75 combined
rays per world were active on average. All 3,456 live and 34,560 combined
visibility decisions matched CPU masks. The dense row forces both grids
every tick. Production gates dense jobs on static captures and has a
separate 18 Hz object schedule. Noise, voxelization, BPS encoding, marker
processing and frame queues are excluded.

The RGB rows include BVH refitting, Warp rendering and unpacking to float
RGB on device. One sample per pixel, textured geometry groups 0 and 2,
no shadows, sites, depth or segmentation. The camera stand-ins would
occlude the view and are excluded. This measures rendering cost at the
requested dimensions. The wrist mount, its occlusion and final field of
view remain untested.

## Lift under contact

The optional contact trace uses actions from the local September BPS
checkpoint on 32 nominal-size lift starts. It gets the original observation
layout with the newer controller block removed. After a successful lift the
trace supplies zero deltas through tick 160. This workload stresses contact
and retention. It does not evaluate a wrist policy. The matched CPU replay
delivered 38,699 steps/s on 16 threads. At 2,048 worlds Warp delivered
262,276 with the same setpoints and 252,755 starting from actions.

The following runs also compute opposing loaded faces, table support,
acquisition reward and success under `shaping=none`, plus joint position,
velocity, previous action and last target. They continue past terminal
events to keep contact loads comparable, so cumulative reward is meaningless.

| Worlds | Drive + physics + scoring + joint state | Add 32×32 RGB | Add 64×64 RGB |
|---|---:|---:|---:|
| 2,048 | 207,298 | 147,938 | 87,874 |
| 8,192 | 448,532 | 238,798 | 142,277 |

At 8,192 worlds, rendering one frame per control step costs 47% of
throughput at 32×32 and 68% at 64×64. The camera view can change that
cost. The sensor-only sweep above has a lighter physics workload, so
rendering takes a larger share of its runtime.

On the same Warp states, the CPU lift reward and success predicate matched
the GPU implementation on 24 sampled ticks including five above target
with a proper grasp (absolute reward tolerance 0.0001). The test copies
the exported contact geom pairs into the legacy geom1 and geom2 fields
that the CPU predicates read. Warp's data export left those fields stale.

**Contact fidelity remains open.** With identical profiled setpoints at
2,048 worlds the maximum final joint discrepancy was 0.332 rad under contact,
compared with 0.00118 rad for random lift actions. The same three source
trajectories reached the existing grasped height threshold on CPU and GPU.
Two ended above target on each engine. Representative final sponge heights
were 150, 12 and 285 mm on CPU versus 144, 20 and 282 mm on GPU. These
are correlated open-loop replays. Small timing differences can change a
contact or bonus and a single passing height check does not imply a
continuous hold. The matched checks below separate the version and backend effects.

Two implementation details mattered. Warp caches fixed geom positions,
so the benchmark updates both ring body and wall positions and verifies
them after kinematics. Also, 192 constraint rows overflowed on the loaded
lift trace. It uses 320 rows for contact tests. All reported trials passed
capacity checks. Solver and line-search iteration limits were reached in
some worlds and recorded separately in the logs. The original integrator,
timestep, collision geometry, contact parameters and solver budgets were
retained.

## Where the trajectories diverge

Use the original 32 contact traces, each 1,600 physics steps long. First
replay the same motor setpoints without feedback. Then restart each of the
51,200 steps on each backend from its CPU 4.2 input, including velocity,
actuator state and acceleration warm start. This separates errors at a
specific contact from differences accumulated over the whole episode.
Counts below exclude sponge-floor contacts. A mismatch means at least one
other geom has a different number of contacts against the sponge.

| Warp 4.2 vs CPU 4.2 | Count mismatches | Box mismatches | Sponge error >0.1 mm per isolated step | Motor error >1 mrad per isolated step | Max final motor error in free replay |
|---|---:|---:|---:|---:|---:|
| Default | 4,208 | 4,197 | 461 | 43 | 0.324 rad |
| Tolerance 1e-8 | 4,208 | 4,197 | 461 | 43 | 0.324 rad |
| Disable multi-contact CCD | 6,370 | 4,197 | 2,536 | 556 | 0.471 rad |
| Primitive box pairs | 37 | 0 | 8 | 0 | 0.036–0.054 rad |

In trace 21, the arm first touches the sponge at step 800, the first
default count mismatch is at 810, and free sponge displacement exceeds
1 mm at 826 (zero-based). CPU reports four contacts each at fixed jaw
box 4 and moving jaw box 2 on step 1,398. Default Warp reports two each.

**Use primitive box pairs in the GPU experiment.** Set
`model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)`
on the Warp input model before `mjw.put_model`. In the pinned 4.2
collision driver this selects the dedicated box routine. Keep multi-contact
CCD enabled and leave the CPU reference unchanged. Of the eight remaining
isolated sponge errors, four occur at the first step and four coincide
with jaw mesh count mismatches. Endpoint error varies between repeated
replays. One displaced sponge still ended 200.6 mm from the CPU endpoint.
The three pickup traces ended at 130.12, 12.44 and 283.80 mm on Warp,
compared with 130.12, 12.44 and 283.87 mm on CPU 4.2.

On the same 2,048-world contact replay, the median rose from **269,692 to
278,464 control steps/s** (+3.25%). The three timed trials ranged from
269,553 to 270,007 and 278,070 to 278,529 respectively. This includes reset
and the recorded setpoints with no camera or policy. Small differences in
subsequent contacts are included in these timings.

**CPU version matters independently.** Identical starts and controls on
CPU 3.5 vs CPU 4.2 produced a maximum final motor difference of 0.366 rad
(trace 24, gripper). Ten traces exceeded 0.01 rad. On CPU 4.2 rounding only
the initial state and inputs to float32 gave a worst final difference of
0.00521 rad. Disabling multi-contact CCD on CPU 4.2 increased the difference
vs 3.5 to 0.412 rad. That flag alone cannot reproduce the old physics.

## Reproduce

From the repository root, using the existing Linux x86-64 Python 3.12
`mujoco_env`. The three pinned wheels are isolated in an ignored directory.
Skip the install when that target is already populated. Regenerate CPU
traces whenever the model, calibration or configuration changes.

```bash
conda run -n mujoco_env python -m pip install --only-binary=:all: --no-deps \
  --require-hashes -r research/warp-requirements.txt --target outputs/warp_bench/packages
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 conda run --no-capture-output -n mujoco_env \
  python -u -m pytest -sv tests/env/review_warp_cpu.py
PYTHONPATH="$PWD/outputs/warp_bench/packages" OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n mujoco_env python -u -m pytest -sv tests/env/review_warp.py
```

The optional contact tests require the local
`logs/ppo_lift/bps_grasp_only_full_20m_20260919/final_model.zip`
checkpoint to generate `contact.npz`. No wrist experiment code is needed.
The local logs in `outputs/warp_bench/` are `cpu_final.log`, `gpu_final.log`,
`extras.log` (8,192-world 64×64 timing and initial export mismatch) and
`reward_check.log` (corrected comparison). Use the original MuJoCo installation for ordinary
training and tests. The GPU overlay contains MuJoCo Core 4.2.0,
MuJoCo Warp 4.2.0 and Warp 1.20.1.

To reproduce the contact investigation after generating the trace, run
the GPU probes first to record the CPU 4.2 states, then the two CPU versions
in order. Logs are in `outputs/warp_bench/{parityfinal2,boxes,version35,version42}.log`.

```bash
PYTHONPATH="$PWD/outputs/warp_bench/packages" OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n mujoco_env python -m pytest -sv \
  tests/env/review_warp_parity.py tests/env/review_warp.py::test_box_timing
conda run -n mujoco_env python -m pytest -sv tests/env/review_warp_versions.py
PYTHONPATH="$PWD/outputs/warp_bench/packages" OPENBLAS_NUM_THREADS=1 \
  conda run -n mujoco_env python -m pytest -sv tests/env/review_warp_versions.py
```
