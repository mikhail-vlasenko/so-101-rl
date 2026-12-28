# Brief: 3D Workbench Audit & Expanded Multi-Task Diversity

**Base revision:** `9c485a8` on `master`.
**Workspace:** Create a dedicated git worktree branched from `HEAD` (e.g. `git worktree add -b codex/workbench-3d-diversity .worktrees/workbench-3d-diversity HEAD`) and do all work there. Do not touch the main checkout.

## Context

We just ported our 2D exploration and completion findings into the 3D MuJoCo Warp stack and verified them on L4 GPUs:
- Generic clean-state `Gated BN-RND` (`src/training/curiosity.py`) solved 2-step `drawer` retrieval to **100.0% (256/256)** with `100.0%` advisory `p_done` precision / `0.0%` false stops, and removed the close-start curriculum on Full-DR `lift` (`83.6%` Full DR / `93.4%` nominal).
- Commit `9c485a8` added **Item 1 & Item 2** for 3D multi-task tabletop training:
  - Frozen dense language embeddings (`bge_small` / `bge_base` in `src/policy/instruction.py`) + learned `goal_proj` + time-parallel 8×8 `SpatialQueries` + `goal_skip` in `src/policy/model.py` (keeping fused cuDNN `nn.GRU` speed).
  - Mid-episode prompt switching without resetting GRU state (`lift.sort.switch_prob`) and terminal-success-only sparse multi-step chains (`study: chains`, `conf/recipe/chains_sparse.yaml`) sharing identical network/critic/mask shapes with `conf/recipe/interactions_dense.yaml`.

Two problems remain before scaling GPU training on multi-task 3D:
1. **`9c485a8` has not yet been adversarially audited** for subtle physics/contact/shortcut/reward/curiosity/switching bugs or kinematic reachability edge cases on the fitted SO-101 arm (`so101/so101.xml`).
2. **Task & object diversity is still too narrow** (only 2 loose objects `sponge` and `brick`, fixed tray/drawer/switch positions, 5 cm drawer travel, and 1 exact canonical sentence per command). In 2.5D, a 2-object × 2-side desk starved unconstrained compositional generalization — real generalization needs genuine object, layout, and action diversity.

## Design Constraints (non-negotiable)

- **Bitter-lesson-aligned, flat continuous control:** One flat recurrent RGB policy conditioned on dense language vectors `z`. **No** discrete `(action, object, side)` slot routers, **no** left/right image mirroring hacks, **no** nearest-neighbor training-vector snapping at inference, and **no** hand-crafted milestone rewards on sparse chains.
- **Keep Warp/cuDNN fast:** Visual goal conditioning must stay time-parallel (never reintroduce a per-tick `h_{t-1}` Python `GRUCell` loop), and keep `worlds` / `episode_ticks` / `ppo.batch` divisibility clean.
- **Language is for convenience, not adversarial NLP:** We do **not** want a 10k-sentence sarcasm/typo/negation benchmark. We want clean, natural everyday phrasing (~10–20 paraphrases per task) so `goal_proj` does not overfit to a single frozen vector per command.
- **Local CPU / MuJoCo verification only** (do not launch Snellius or Colab jobs).

## Part A — Adversarial Audit of `9c485a8`

Read and try to break `src/workbench/{sort,interactions,chains,objects,masks,world}.py`, `src/policy/{model,instruction,checkpoint}.py`, `src/sim/env.py`, `src/training/curiosity.py`, `src/training/ppo.py`, and `src/evaluation/sort.py`:

1. **Shortcuts, leaks, and reward/curiosity bugs:**
   - Can the arm trigger `switch`, `drawer`, `placement`, or `chains_sparse` completion accidentally or via a physics exploit?
   - Does `Sort.physics_state()` exclude all task-judge / goal / progress leakage and avoid solver-jitter noisy-TV issues?
   - Check `done_target` across `hold`, `inside`, `open`/`close`, `high`/`low`, `chains_sparse` (stage 0 vs. final stage), and mid-episode `switch_prob` ticks (especially the exact tick a prompt switches while holding an object or settling on a tray).
   - Check mid-episode prompt switching edge cases: switching while holding an object, switching to a fixture that is already near its target endpoint, switching between two fixture goals, and advantage grouping (`episode_group`).
2. **CPU MuJoCo kinematic & contact reachability audit (fitted drives, `so101/so101.xml`):**
   - Check continuous collision-free approach, grasp, lift, transport, release, and withdrawal across all 10 atomic goals and all 4 chains (`switch_then_drawer`, `drawer_then_sponge_left`, `switch_then_brick_right`, `switch_drawer_sponge_left`), specifically auditing `far_sponge`, tray rims, offset drawer handle (`5 cm` vs. `10–12.5 cm` travel), and switch detent forces.
   - Verify CPU MuJoCo vs. Warp fixture behavior (`detent`, `drawer_slide` friction/damping, jaw contacts on `brick` vs. `sponge`).
3. **Fix any real bugs found** and add targeted regression tests under `tests/`.

## Part B — Expanded 3D Tabletop Diversity + Reachability Proof + Everyday Phrasing

Think independently about what tabletop diversity transfers best to a real SO-101 desk (beyond just listing more copies of the same thing):

1. **Richer objects, layouts, and skills:**
   - Note that `src/workbench/world.py` already defines `block`, `eraser`, and `platform` — evaluate wiring 4 distinct objects (e.g., sampling subsets per episode, or 3–4 visible objects) and randomized fixture/tray/object poses where physically reachable without arm or cabinet collisions.
   - Explore additional physically crisp skills that make sense on a real wrist-camera desk (e.g., `touch` / `tap`, `put in drawer`, `retrieve from drawer`, `hold over tray`, `put beside`, or multi-object swaps/chains) and keep auxiliary segmentation masks (`Masks`) clean and consistent.
   - Ensure every expanded spawn and orientation is **proven physically reachable** by an automated CPU MuJoCo kinematic/collision check (reject unreachable spawns cleanly rather than training on impossible starts). Visually render and inspect top-down + wrist camera views to verify visibility, lighting, and non-overlapping geometry.
2. **Clean everyday phrasing bank:**
   - Author 10–20 clean, natural everyday phrasings per atomic command and chain (e.g. concise imperative and polite everyday variants, no adversarial tricks), integrated cleanly with `src/policy/instruction.py` so training can sample from the phrasing bank per episode (while eval tests held-out clean phrasings and held-out combinations).
   - Keep `interactions_dense.yaml` and `chains_sparse.yaml` working cleanly, and add a new recipe (or clean opt-in config) for the expanded tabletop ready to run on Colab L4 / 4090.
   - Update `panel/registry.py` (`RECIPES`) if you add recipes.

## Deliverables

1. Clean, tested code and regression tests (all CPU tests passing under pytest; document any CUDA/Warp-only tests cleanly).
2. A concise, evidence-backed report at `research/workbench_3d_audit_and_diversity_report.md` covering:
   - Every bug/shortcut/edge case found and fixed in Part A (with repros or test links).
   - Kinematic reachability & visual verification results for the current and expanded tabletop.
   - The new task/object/phrasing matrix and exact `src.train` / `src.eval` commands ready to run on GPU.
3. Commit your verified changes cleanly in your worktree before handing off (do not push unless asked).
