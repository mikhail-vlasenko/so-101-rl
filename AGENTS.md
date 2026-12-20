# MuJoCo RL Training — SO-101

Train RL policies in MuJoCo for the SO-101 arm and run them on the real arm.
Scene: `so101/scene.xml`, meshes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101).
Long-term tasks and known sim-to-real gaps live in `TODO.md` — check it, and add
follow-ups there instead of inlining them. Every entry must describe unresolved,
actionable work: a concrete next step, investigation, or decision. Do not use it
for completed work, measurements, conclusions, or project status. Delete entries
when the work is completed, abandoned, or superseded.

When a change meaningfully improves training, evaluation results, reliability,
or real-arm deployment, update [IMPROVEMENTS.md](IMPROVEMENTS.md) in the same
change or when the evidence arrives. Record the date, what changed, the
baseline and outcome, the scope and any trade-offs, and a link to the evidence.
Keep earlier findings visible if later results qualify them. Routine runs and
implementation details belong in commit history or module documentation.

Module docstrings and `conf/*.yaml` comments are the primary documentation. This
file holds only cross-file contracts, gotchas, and commands — keep it that way.

## Working tree

- Check `git status --short --branch` before editing. A clean checkout is fine
  to use directly. If there are unrelated changes or another session is editing
  here, prefer a separate worktree from the intended base, e.g.
  `git worktree add -b codex/lift-audit .worktrees/lift-audit HEAD`.
- Commit your own verified changes before finishing unless asked otherwise.
  Put generated files in ignored directories such as `outputs/` or `logs/`.
  Add narrow ignore rules for recurring artifacts. Keep source and tests visible.
- Recheck status before handing off. Leave no pending changes of your own.
  Preserve other people's work, including untracked files. If anything of yours
  must stay uncommitted, explain why.

## Map

- `src/` — default RGB lift pipeline (`lift_env.py`, `train.py`, `eval.py`,
  `ppo.py`, `curriculum.py`). See [training.md](training.md) for setup.
  Older SB3 pipeline (`bps_train.py`, `bps_eval.py`, `bps_lift_env.py`,
  `base_env.py`, `distill.py`), obs pipeline (`obs_history.py`,
  `obs_norm.py`, `camera_sim.py`, `marker_noise.py`), control chain (`units.py`,
  `servo_profile.py`)
- `conf/` — Hydra config. `config.yaml` owns all hyperparameters; groups: `recipe` (lift), `env`
  (reach/lift/pickplace/multitask), `dr` + `shaping` (curriculum stages)
- `real/` — `vision/` (camera + marker detection/pose primitives), `calib/`
  (calibration stack), `tracking/` (stereo/SAM tracking, shape dataset + dense
  evaluation), `rollout/` (rollout scripts, `rollout_common.py` core,
  `frame_bus.py` camera fan-out, `object_obs.py` asynchronous SAM+dense BPS),
  `diagnostics/` (one-off reads), `twin/` (digital twin,
  `python -m real.twin.digital_twin`); `marker_spec.py` stays at the top — the
  tag/marker source of truth every subpackage reads
- `sysid/` — real-vs-sim dynamics fitting (record → replay → analyze → fit) and
  probes. The calibrated motor parameters are baked into `so101/so101.xml`.
- `panel/` — web control panel (`python -m panel`, port 8800)
- `tests/{env,training,control,sysid,panel,real}` — pytest
- `scripts/` — diagnostics + marker sheet generation

## Contracts and gotchas

- **Default lift** uses MuJoCo Warp and TorchRL. The actor sees wrist RGB
  and motor feedback. Keep simulator truth in the critic and auxiliary labels.
  Use `lift.*` overrides and `+recipe=staged` for success-based progression.
  Store the resolved lift block with the run and keep `.pt` weights separate
  from SB3 `.zip` checkpoints.
- **BPS observation**: `[state block per history tap | current BPS block | current controller state | privileged tail]`; the tail is
  critic-only and zero-padded on the real arm (layout doc:
  `src/base_env.obs_dim_for` / `priv_dim_for`). The policy sees AprilTag poses for
  the arm markers and the tag-free dual-channel cube obs (live triangulated
  centroid + one current/held dense-surface BPS block,
  `src/{shape_obs,bps}.py`), never GT state; a hidden tag or channel
  holds its last value while its age channel grows. The sponge's tag id 1 is
  EVAL-ONLY (dataset GT / legacy distillation), never on the obs path.
- **SB3 checkpoint compatibility**: anything that changes obs dim (`history_taps`,
  `prev_actions_n`, `marker_include_rot`) or the `src/obs_norm.py` constants
  requires adapting checkpoints. Use distillation or explicit observation-space
  surgery that updates actor/critic inputs, normalization and saved spaces
  together, then PPO fine-tune (`resume=`) for the new inputs and mechanics.
- **Camera poses**: the real pipeline never stores one — every camera re-anchors
  per frame from the table tag, coasting on the last EMA'd anchor while the tag
  is occluded (`real/rollout/marker_obs.py`; the dense worker follows the same
  anchor contract). The sim mounts
  (`so101.xml` `tag_cam_mount` / `tag_cam_aux_mount`) are snapshots of that
  anchoring, so **re-run `real.diagnostics.snapshot_cam_mount --camera <main|aux>`
  after any remount** — otherwise sim visibility, spawn rejection and the fk twin
  model a camera that isn't there. **Geom group 1 is reserved** for the cameras'
  visible stand-ins: the cube-visibility raycasts start inside those geoms and
  mask the group out (`src/base_env._OCCLUDER_GEOMGROUP`), so anything else put
  there silently stops occluding.
- **Camera snapshot rate**: the env only snapshots a substep when
  `CameraSim.needs_state` claims it for a scheduled capture — the snapshot
  resolves occlusion against both cameras and dominates the cost of a step.
  Anything that consumes world state per *frame* must go through the schedule,
  not the substep loop.
- **Sim/real twins**: some behavior is implemented twice and must stay identical —
  marker hold-last-pose/age (`src/base_env.py` ↔ `real/rollout/marker_obs.py`),
  `ObsHistory` feeding, `action_to_target`. Change one side, change the other;
  contract tests in `tests/` pin them. The cube channels are single-sourced:
  both sides drive `src/shape_obs.ObjectChannelDriver` and
  `src/bps.BPSObsState` — never fork them
  (pinned by `tests/real/test_object_twin.py`).
- **BPS controller interface**: actions integrate from the previous limited command.
  The 18 command/profile features are current-only: after BPS in cube tasks,
  after previous actions in reach. Hardware estimates the profile from issued
  commands in policy time, matching simulation.
- `src/units.py` is the single source of the action → rad → servo-raw chain; never
  hand-derive the raw clamp.
- CPU, Warp and hardware share the calibrated servo profile in
  `real/twin/constants.py`. Use the compiled XML directly. Keep candidate
  drive fits confined to System ID and motor DR centered on the XML.
- New real rollout scripts must build on `ArmLoop` (`real/rollout/rollout_common.py`) —
  never reimplement the per-tick command shaping.
- **SB3 curriculum** = the `dr`/`shaping` config groups + the crutch flags
  (`marker_always_visible`, `cube_smallest_face_only`, `cube_no_flat_spawns`).
  None change obs dim, so
  they can flip across `resume` (which re-applies the composed config's
  hyperparameters — see `conf/config.yaml`). Shaping goes `none → light → full`;
  skipping `light` makes the policy stop touching the cube.
- The manipulated object is a 6×4×2.5 cm sponge, still named `cube_*` everywhere.
- The panel has **no auth** — `--host 0.0.0.0` only on trusted networks. Keep
  `panel/registry.py` updated when adding scripts or args. `--reload` SIGINTs every
  live run on each edit — don't use it mid-rollout.

## Usage

All commands run in the `mujoco_env` conda env:

```bash
# With the Warp and TorchRL dependencies described in training.md
python -m src.train --run outputs/policies/example +recipe=staged
python -m src.eval --run outputs/policies/example --checkpoint final.pt --lift policy
python -m panel

# Older SB3 workflows
python -m src.bps_train env=lift                     # or pickplace (default), reach, multitask
python -m src.bps_train env=lift wandb.enabled=false train.total_timesteps=200000
python -m src.bps_train resume=path/to/ckpt.zip
python -m src.bps_eval model=best                    # or latest / path/to/model.zip
python -m src.show_starts                        # visualize spawn positions
python -m src.distill env=lift distill.teacher=old.zip   # regimes: distill block in config.yaml
```

When launching training from an agent (no interactive shell), use
`conda run -n mujoco_env python -m src.train ... > run.log 2>&1` via the agent's
background-execution mechanism, not shell `&` — `&` plus `conda run`'s stdout
buffering has been flaky.

### Snellius (optional)

Run experiments on Snellius **only with the user's authorization**, within
the agreed compute budget. An open session alone does not grant permission.

Use the [Doornode shell and budget ledger](snellius/controller.md) from the main desktop
checkout, even for experiments on other branches. For shell access use
`python -m snellius shell 'squeue --me'` or `python -m snellius shell`.
Keep commands short. Write scripts locally, including one-offs, commit and
push them, then run the published version with arguments. Never paste code
into the pane to create or execute scripts. Use Open OnDemand Files for downloads.
Check `python -m snellius status` locally. Share one named budget per grant
across worktrees. Reserve GPU time before each submission, use the reservation
token as the Slurm job name and record the job ID and final usage locally.
Check the published revision, monitor jobs and inspect failures yourself.

Improve the shared scripts and [setup guide](snellius/README.md)
as you go so future experiments take fewer manual steps.

## Stack

Hydra + MuJoCo Warp + TorchRL (PPO), legacy Stable-Baselines3 (PPO/SAC) + W&B (`mvlasenko/robot-arm`), conda env
`mujoco_env`. Real-arm extras: `pip install -r requirements.txt`. The twin's
tkinter needs the conda-forge Xft tk build (default `noxft` tk renders unreadably
small): `conda install -n mujoco_env -c conda-forge 'tk=8.6.13=xft_*'`.

## Coding Principles

- **Default to replacing the old path.** Before adding a flag, mode, or
  parallel implementation, identify a current caller, experiment, artifact,
  or safety requirement for each path. If the new behavior supersedes the
  old one, migrate its callers and remove it in the same change.
- **Share decisions that must agree.** Find the existing implementation
  before writing another. If two paths differ in one rule, isolate that rule
  and share the rest. Keep independent checks and genuinely different
  protocols separate when combining them would hide the difference.
- **Keep compatibility at the boundary.** Translate supported older formats
  when reading them. Write only the current format. Loading a saved policy
  rarely requires keeping its original trainer or launch options.
- **Give experiments an exit.** Prefer a recipe for a change in settings.
  Keep one-off comparisons outside the normal training path. When a study
  ends, preserve the result and revision and retire superseded machinery.
- **Fail fast, fail loud.** No blanket `try/except`, no `except Exception`, no
  swallowing errors. If something breaks, let it crash with a clear traceback. Only
  catch specific exceptions when there's a real recovery path.
- **No magic.** No `getattr`/`setattr` with string keys, no `**kwargs` passthrough
  when explicit args work, no dynamic dispatch when a simple `if`/`dict` suffices.
  Code should be readable without running it.
- **Single source of truth.** Define each constant once. Use `conf/config.yaml`
  for shared defaults and recipes for experiment overrides. Use the same
  Hydra keys in the CLI, panel and launchers. Read the composed values.
- **No broken intermediate states.** Don't leave code half-working. If a change
  touches multiple files, all files must be consistent before moving on.
  Tests/imports should pass at every step.
- **Explicit over defensive.** Require values instead of falling back to defaults
  silently (`cfg["key"]` not `cfg.get("key", default)`). If a required value is
  missing, that's a bug — surface it immediately.
- **Review what became obsolete.** Before committing, search for the old
  names in code, config, launchers, panel forms, tests and docs. Remove
  unused code and stale references within scope. Check saved artifacts and
  hardware contracts before treating a missing caller as proof of disuse.
- **Keep comments current.** Explain constraints, units and surprising
  decisions. Leave change history in Git and findings in `IMPROVEMENTS.md`.
- **Detailed commit messages.** For non-trivial changes, use a descriptive subject
  plus a body that explains the behavior and contracts changed, important cross-file
  effects or decisions, and the verification performed. Avoid subject-only summaries
  that make the diff necessary to understand the commit.
- **Test a failure you can name.** Verify environment, reward and observation
  behavior with pytest under `tests/` instead of inline scripts. Set inputs
  explicitly. A harmless refactor or tuning change should leave the test
  valid. Pin exact values, layouts or wording only when they are part of
  the contract. Exercise third-party behavior through the project code
  that depends on it.

### Questions to ask before finishing a nontrivial change

1. What can I delete because of this change?
2. Which future changes am I making harder or more expensive?
3. Would I introduce every remaining option if I were implementing this
   feature from scratch today?
