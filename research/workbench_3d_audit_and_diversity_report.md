# 3D Workbench audit and diversity

28 December 2026 · Audited `9c485a8` from worktree base `e704bf2`. Only the two
research briefs changed between those revisions. All runs here were local
CPU runs. No GPU training, hardware execution or policy success measurement
was performed.

## Audit findings

- **Curiosity leaked target identity.** Switching the judge from sponge to
  brick changed the selected pose and gripper-relative vector in
  [LiftEnv](../src/sim/env.py) on an unchanged desk. Multi-object RND now reads
  arm state and each physical pose once in fixed order, plus fixture state.
  It masks parked bodies, canonicalizes quaternion sign and rounds tabletop
  features to 0.001 in scaled units before the existing 0.01 normalization
  floor. The [regression](../tests/env/test_interactions.py) changes the goal,
  judge counters, quaternion sign and tiny switch speed, then moves an object
  as a positive control. Visible isolation or device position can still
  correlate with the request. No judge flags enter curiosity.
- **Wrong tray and stale carry.** The first quiet tick in either tray used to
  label Done. The advisory target now requires the requested side. Carry
  memory belongs to the physical tray and support must persist to the final
  substep. A push alone cannot earn placement. Hold labels start after one
  full high-grasp tick. Placement and fixture labels start after one eligible
  settle tick. A switch clears those counters before the new observation.
  Chains suppress labels until their final stage.
- **Fixture shortcuts.** A proximal link could register handle or paddle
  contact. A device moved out of order could then pass with a late tap.
  [Contact flags](../src/sim/contacts.py) now recognize fingers including
  their outer meshes. [Controls](../src/workbench/interactions.py) requires
  contact beginning on the far half, the requested endpoint, low speed and
  six contact-free ticks. A pre-actuated chain device must be moved back
  and operated again. Completed steps are ordered events, with no requirement
  to keep earlier devices latched forever.
- **Handoffs.** Reset-time endpoint choices could be stale at the actual
  switch. The next device command now uses its live position and changes
  devices if that would repeat the request. A tap on an already raised
  load is redirected. A carried object is exempt from wrong-pickup failure
  only until lowered. Previously the exemption lasted the rest of the episode.
  [Tests](../tests/env/test_interactions.py) cover loaded pre- and post-win
  switches, settling, device reversals and physical continuity.
  [PPO](../src/training/ppo.py) normalizes by the command that generated each
  action, including the old command on the switching tick. GAE and GRU
  history continue across the handoff. Per-request training success still
  groups whole episodes by their initial request.
- **Sparse rewards.** Effort previously incurred a cost even before any
  progress. [Chains](../src/workbench/sort.py) now pay only the final
  completion once, including under nonzero actions. Gated BN-RND is a
  separate training bonus. The actor keeps the whole chain text throughout.
- **Language and transfer.** The original BGE-small revision failed on a
  cold cache. The corrected revision matches the project's 2D encoder.
  Cache lookup now respects the active directory, two stale test imports
  were corrected and saved chain names are expanded when checking for
  prior exposure to a held-out placement. [Network tests](../tests/training/test_multitask_goals.py)
  cover online versus compacted replay, gradients, checkpoint restoration
  and direct atomic-to-chain transfer. Fused GRU and time-parallel queries
  needed no architectural change.

## Physical checks

[Replay](../src/workbench/reachability.py) solves fingertip waypoints in
scratch data, interpolates actuator references with gravity compensation
and steps the fitted mounted XML at 150 Hz. It rejects unintended contacts
at each step. Only the arm moves the loose objects. A 6 mm approach offset
keeps the fixed pad clear before closing. These are physical paths from a
common start, bypassing action quantization and firmware profiling. They
establish feasible paths for the tested scenes, without guaranteeing success
from every randomized arm pose or after arbitrary interruptions.

| Probe | CPU result |
|---|---|
| Original ten commands | Both slot orders passed centered holds, both tray deliveries, drawer open/close and switch up/down. |
| Original four chains | Both orders passed all four. Switch → drawer took 1,625 substeps, drawer → sponge left 2,080, switch → brick right 1,955 and switch → drawer → sponge left 2,830 of 3,000. |
| Open drawer, high switch, pair corners | 16 of 64 paths hit the camera against the drawer front, all on the far slot at −0.45 rad yaw offset. Moving the midpoint from 218 to 206 mm and reducing jitter to ±0.22 rad gave 0 of 64. Both objects shared the same corner offset in this stress test. |
| Offset drawer | The 50 mm slide reached both stops. The 100 mm trial opened 89.7 mm and hit the left tray rim during closing. At 125 mm the drawer intersects the tray. Retained 50 mm and the 41 mm open threshold. |
| MuJoCo versus Warp on CPU | With 1.2 N·s/m damping and 0.15 N friction the slide coasted from 18 to 19.68 mm. The gravity-balanced 18 N/m detent peaks at 0.45 N. Starts at 10 and 40 mm settled to 0.13 and 49.87 mm after 40 steps. Both engines agreed within 0.1 mm. Matched lifted snapshots had opposing loaded faces on both objects. |
| Expanded bank | All eight layouts passed reset checks at four device endpoint combinations. With the drawer open and switch high, 32 tap paths and 64 deliveries passed. Each delivery included 150 uninterrupted held substeps, a loaded carry, withdrawal and 60 quiet supported substeps. All 32 fixture operations passed. |

[Path tests](../tests/env/test_tabletop_paths.py) exercise native MuJoCo and
Warp CPU kernels. [Visual review and corner sweep](../tests/env/review_tabletop.py)
write to `outputs/tabletop/`. Inspected top-down MuJoCo and 64² Warp wrist
views with the training tray colors. The white jaws partially obscure the
near slots from above. Wrist views separate the green scrub face, red brick,
blue block and pink eraser under fixed lighting. Some objects clip at the
image edge. Before proposal filtering, 67/128 arm poses on the adjusted
two-object desk and 42–51/128 per expanded layout exposed at least 16 pixels
of **each** object. The reset sampler rejects collisions and insufficient
coverage. The fixtures may require a wrist scan.

## Task and language matrix

| Recipe | Physical requests | Worlds × ticks | PPO batch |
|---|---|---:|---:|
| `interactions_dense` | Sponge and brick × hold, left, right, plus open, close, high, low | 480 × 200 | 4,800 |
| `chains_sparse` | The four ordered sequences above | 480 × 300 | 4,800 |
| `tabletop` | Sponge, brick, block, eraser × hold, touch, left, right, plus the four fixture commands | 456 × 200 | 4,800 |

The [bank](../src/workbench/layouts.py) permutes all four bodies across near
and far slots on both sides. It varies yaw, tray centers by ±14 mm in X and
±4 mm in Y, and the shared fixture mount by ±8 mm in Y. Startup rejects the
bank if replay fails. No extra continuous jitter follows validation.
A touch requires jaw contact, withdrawal and stable support. A pinch, lift
or displacement over 15 mm fails it. The two new object masks extend the
original six channels. Atomic and chain policies retain identical widths.

[Everyday requests](../src/policy/instruction.py) provide ten training
wordings and two held-out wordings for each of 20 atomic requests and four
chains. Verified 288 distinct texts with frozen BGE-small on CPU, producing
unit-length 384-wide vectors. Training draws a wording at reset and on
handoff. Evaluation uses held-out wording on paired starts, with switching
disabled. Tabletop excludes `eraser_right` from both training draws and
scores all 20 commands. Compare `held_out_success`, `seen_placement_success`
and `generalization_gap`. The held-out wording split is shared between seen
and unseen combinations. It does not measure performance on unrestricted
human language.

## Verification and reproduction

The full suite passed **1,137 tests** with **35 CUDA-only skips**. The
separate visual and corner review passed **3 tests**. The only warning was
a Starlette TestClient deprecation. CPU Warp exercised rendering, kinematics,
fixture dynamics and contact kernels. CUDA graph capture, GPU PPO throughput
and memory use remain unverified. This host used the existing Python 3.12
`outputs/test/mujoco_env`, MuJoCo and MuJoCo Warp 4.2.0, Torch 2.10 CPU,
OSMesa and worktree-local test dependencies, including OpenCV 4.13 and the
SMS/STS servo SDK. Only BGE-small was downloaded and exercised.

Use the [wrist environment](../training.md), SciPy and
`transformers==4.51.3`. The first uncached encoding needs access to the pinned
model. For the visual review use an available OpenGL backend such as OSMesa.

```bash
python -m pytest -q -rs
MUJOCO_GL=osmesa python -m pytest -qs tests/env/review_tabletop.py
```

GPU commands for a future comparison follow. The 24M active-step budgets
are example settings. Use fresh run directories.

```bash
python -m src.train --run outputs/policies/atoms recipe=interactions_dense lift.run_name=atoms lift.total_steps=24000000
python -m src.eval --run outputs/policies/atoms --checkpoint final.pt --lift policy
python -m src.train --run outputs/policies/chains recipe=chains_sparse lift.run_name=chains lift.total_steps=24000000 lift.init_checkpoint="$PWD/outputs/policies/atoms/final.pt"
python -m src.eval --run outputs/policies/chains --checkpoint final.pt --lift policy
python -m src.train --run outputs/policies/tabletop recipe=tabletop lift.run_name=tabletop lift.total_steps=24000000
python -m src.eval --run outputs/policies/tabletop --checkpoint final.pt --lift policy
```
