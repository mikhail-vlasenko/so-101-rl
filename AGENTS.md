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
change or when the evidence arrives. Keep entries concise — a few lines per
finding with the date, what changed, baseline vs. outcome, scope/trade-offs,
and evidence links — and keep earlier findings visible if later results
qualify them. Routine runs, tables, and implementation details belong in
commit history, `research/`, or module documentation.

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
- Run `git push` as its own standalone command (no chaining, shell expansions,
  or redirections) so the project's `command(git push)` allow rule matches
  without pausing on a permission prompt.

## Map

- `src/` — wrist commands (`train`, `eval`, `lift_replay`, `video`). See
  [training.md](training.md) for setup. `policy/` owns network and run
  settings, `training/` owns PPO and curricula, `evaluation/` owns audits.
  `sim/` contains Warp physics and rendering, `tasks/` contains task rules,
  `control/` shares servo commands with hardware and `observations/` contains
  the CPU reference scene and camera pipeline.
- [`src/metrics/`](src/metrics/AGENTS.md) — read before changing tasks,
  training metrics, evaluation or W&B logging (`src/metrics/wandb.py`).
- `conf/` — Hydra config. `config.yaml` owns the defaults. `recipe` selects
  wrist experiments, `env/lift.yaml` defines the scene and control settings,
  and `dr` supplies CPU sensor and sponge variation.
- `real/` — `vision/` (camera + marker detection/pose primitives), `calib/`
  (calibration stack), `tracking/` (stereo/SAM tracking, shape dataset + dense
  evaluation), `rollout/` (`ArmLoop` in `rollout_common.py`,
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
  The default `recipe=staged` trains a GRU with success-based progression.
  Change tasks with `recipe=...` and settings with `lift.*` overrides.
  Store the resolved lift block with the run.
- **Frozen wrist rollout** (`python -m real.rollout.wrist_rollout --run RUN`)
  defaults to device-free replay. Torque requires explicit `--live`, fresh
  panel confirmation when launched there, and passing drive, servo, calibration,
  camera and timing preflight. Drive mismatch inspection is offline only.
  Done is advisory. Stop requests a fresh hold and leaves torque on.
  See the [bench checklist](research/frozen_wrist_rollout_report.md).
- **CPU observation** uses state history, one current BPS block and the
  current controller state. Hidden channels hold their last value while
  their age increases. Sponge tag 1 is for dataset evaluation only.
- **Camera poses**: the real pipeline never stores one — every camera re-anchors
  per frame from the table tag, coasting on the last EMA'd anchor while the tag
  is occluded (`real/rollout/marker_obs.py`; the dense worker follows the same
  anchor contract). The sim mounts
  (`so101.xml` `tag_cam_mount` / `tag_cam_aux_mount`) are snapshots of that
  anchoring, so **re-run `real.diagnostics.snapshot_cam_mount --camera <main|aux>`
  after any remount** — otherwise sim visibility, spawn rejection and CPU replay
  model a camera that isn't there. **Geom group 1 is reserved** for the cameras'
  visible stand-ins: the cube-visibility raycasts start inside those geoms and
  mask the group out (`src/observations/cpu_env._OCCLUDER_GEOMGROUP`), so anything else put
  there silently stops occluding.
- **Camera snapshot rate**: the env only snapshots a substep when
  `CameraSim.needs_state` claims it for a scheduled capture — the snapshot
  resolves occlusion against both cameras and dominates the cost of a step.
  Anything that consumes world state per *frame* must go through the schedule,
  not the substep loop.
- **Sim/real twins**: some behavior is implemented twice and must stay identical —
  marker hold-last-pose/age (`src/observations/cpu_env.py` ↔ `real/rollout/marker_obs.py`),
  and `action_to_target`. Change one side, change the other.
  Both sides drive `src/observations/shape_obs.ObjectChannelDriver` and
  `src/observations/bps.BPSObsState` — never fork them
  (pinned by `tests/real/test_object_twin.py`).
- `src/control/units.py` is the single source of the action → rad → servo-raw chain; never
  hand-derive the raw clamp.
- CPU, Warp and hardware share the calibrated servo profile in
  `real/twin/constants.py`. Use the compiled XML directly. Keep candidate
  drive fits confined to System ID and motor DR centered on the XML.
- New real rollout scripts must build on `ArmLoop` (`real/rollout/rollout_common.py`) —
  never reimplement the per-tick command shaping.
- The manipulated object is a 6×4×2.5 cm sponge, still named `cube_*` everywhere.
- The panel has **no auth** — `--host 0.0.0.0` only on trusted networks. Keep
  `panel/registry.py` updated when adding scripts or args. `--reload` SIGINTs every
  live run on each edit — don't use it mid-rollout.

## Usage

All commands run in the `mujoco_env` conda env:

```bash
# With the Warp and TorchRL dependencies described in training.md
python -m src.train --run outputs/policies/example
python -m src.eval --run outputs/policies/example --checkpoint final.pt --lift policy
python -m panel
```

When launching training from an agent (no interactive shell), use
`conda run -n mujoco_env python -m src.train ... > run.log 2>&1` via the agent's
background-execution mechanism, not shell `&` — `&` plus `conda run`'s stdout
buffering has been flaky.

For W&B experiments, set `lift.run_name` to the short label you want in
the chart legend. Name the difference being tested, e.g. `low-lr` and
`high-lr`. See [run naming](src/metrics/AGENTS.md#run-naming).

### Snellius (optional)

Run experiments on Snellius **only with the user's authorization**, within
the agreed compute budget. An open session alone does not grant permission.
Follow the [Snellius skill](snellius/skills/snellius/SKILL.md). Request a
full A100 on `gpu_a100` unless the user explicitly requests an H100.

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

### Colab (optional)

Run experiments on Google Colab **only with the user's authorization**. Follow
[colab/README.md](colab/README.md). Commit and push the target revision to
`origin` first. Colab Pro allows one active GPU session at a time. Prefer
**L4 first** (lowest CU/hr), falling back to A100 only if L4 stays unavailable
or the user asks for A100.

- **Default to the queue worker** (`colab/queue.py`) instead of manually
  juggling `--keep`, `--reuse-session`, `503` retries, or `colab stop`:
  enqueue jobs with `python3 colab/queue.py add --gpu L4 --run-name <name> -- <hydra args>`
  and start a worker with `python3 colab/queue.py run --gpu L4` (retries
  `503`/capacity errors for 50 min, reuses one warm VM across jobs, downloads
  each run immediately, holds the VM warm for `--idle-minutes 5` by default so
  follow-ups skip `503`s, and guarantees `colab stop` on idle timeout, failure,
  or signal). Pass `--idle-minutes 0` to stop immediately after the last job,
  or `add` more jobs while a worker is already running.
- For a single one-off run, `python3 colab/submit.py --gpu L4 -- <hydra args>`
  also retries capacity errors for 50 min and stops the VM on exit.
- Check `colab sessions` and `colab usage` if a launcher is killed abruptly.

## Stack

Hydra + MuJoCo Warp + TorchRL (PPO) + W&B (`mvlasenko/robot-arm`), conda env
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
