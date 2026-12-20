# Visual exploration and drawer retrieval

The desktop policy uses a single wrist camera, motor feedback and a GRU.
Its lift parent was trained for 30 minutes on a visible sponge. The
drawer policy receives no scripted actions or intermediate milestone
payments. Time, effort and table costs apply before the 100 mm pull.
The existing reaching, alignment, grasp and lift reward terms become
available on the next tick. The original task requires a 100 mm
unsupported lift for 0.4 seconds within 20 seconds.

This run uses simulator supervision. Predicting visible sponge, jaw,
tray and handle pixels trains the visual encoders. The lift-style critic
inherits the previous value network and also sees drawer position,
velocity and open status. These signals do not enter the actor as inputs.
No geometry regression loss is used. The [episodic bonus](../src/training/visual_curiosity.py)
uses only the distance to earlier wrist views in the same episode in a
frozen random feature space. Episode boundaries reset this memory.
The task gives no bonus for any particular object or direction of movement.

## Reproduce the desktop run

The original runs used `c31e750`. These commands use the current
[recipe](../conf/recipe/drawer_visual.yaml) and the CLI for transfers.
Use fresh output directories. If the original lift parent is unavailable,
train a global-spread GRU first. A new parent can change the outcome.

```bash
parent=outputs/policies/lift-global32-drive-s31951
# Only needed to train a new parent.
python -m src.train --run "$parent" recipe=staged_drive \
  lift.ppo.adaptive_spread=false lift.seed=31951 lift.eval_seed=918731 lift.seconds=1800
```

The first drawer stage starts a fresh four-channel decoder. The second
continues from both saved networks and turns off the exploration bonus.

```bash
parent=outputs/policies/lift-global32-drive-s31951
first=outputs/policies/visual-reproduction
second=outputs/policies/visual-reproduction-hold

python -m src.train --run "$first" recipe=drawer_visual \
  lift.seed=31951 lift.seconds=1200 lift.init_checkpoint="$parent/final.pt"
python -m src.train --run "$second" recipe=drawer_visual \
  lift.init_checkpoint="$first/final.pt" lift.init_decoder="$first/segmentation.pt" \
  lift.drawer.experiment=retain lift.drawer.curiosity.method=none \
  lift.ppo.init_spread_multiplier=1 lift.ppo.lr=0.00008 lift.ppo.final_lr=0.00003 \
  lift.hold_ticks=30 lift.seed=76853 lift.seconds=600
python -m research.drawer_audit --seed 182683 --worlds 1024 --solver-factor 4 \
  --out outputs/visual-reproduction-audit "$first" "$second"
```

The recorded runs are `vision-episodic-splitPriv-s31951` and
`vision-retain-s76853` under `outputs/policies/`. Stage one used
1,195.33 seconds. The continuation used 596.74 seconds, or 29m52s total
excluding pretraining, setup and evaluation. Wall time determines the
learning-rate schedule, so rerunning can yield different policies.

## How long did it hold?

The [audit](drawer_audit.py) uses a common environment with the 0.4 s
goal and checks retention through the full deadline. At the higher
40/80 solver limits there were no flags or table registrations before
first success in these final checkpoint replays. The final row combines
three sets of starts for the same trained policy. It is not three
independent training runs.

| Training | Evaluation seed | Retrieved | Held ≥2 s | Held at deadline |
|---|---|---:|---:|---:|
| 20 min, no bonus | 182683 | 0/1024 | 0 | 0 |
| 20 min, episodic | 182683 | 1021/1024 | 582 | 73 |
| +10 min, longer hold | 182683 | 1024/1024 | 1024 | 1023 |
| +10 min, longer hold | 490711 | 1022/1024 | 1022 | 1018 |
| +10 min, longer hold | 846271 | 1024/1024 | 1023 | 1020 |
| Longer hold, combined | All three | 3070/3072 | 3069 | 3061 |

The continuation jointly changed training time, hold duration, curiosity
and learning rate. It followed inspection of the first evaluation seed.
The latter two sets were checked afterward. Median retrieval times for
the continuation were 3.20, 3.20 and 3.27 seconds. On the separate
standard replay requiring the saved two-second goal with lower solver
limits, it achieved 255/256 with 58 solver flags. The cabinet and
sponge start in fixed poses. These measurements do not establish
robustness to a moved cabinet or the real robot.

### Replay after the refactor

On evaluation seed 490711, the saved continuation retrieved 1,022/1,024
and retained 1,016 at the deadline on `0e18e96`. The port returned an
identical audit including the start digest and paired success bits. The
historical replay used a different start digest and retained 1,018.
Its results above remain separate.

For an interrupted run without `final.pt`, pass `--steps-only --seconds 300`
to `research.drawer_audit` to replay the last periodic checkpoint at or
before five minutes. Repeat `--seconds` to compare more time budgets.

## First retrieval and learning speed

The [timing analysis](visual_progress.py) uses 7,482 logged PPO batches
from the 34 completed Snellius runs. All 34 sampled a retrieval in the
first minute, 25 of them before any PPO update. Exploration noise and
lift pretraining were present from the beginning. Each row aggregates
256 parallel episodes. Its timestamp includes the update, so the first
positive row bounds the event time from above.

On A100 seed 49201 with four masks and the inherited critic, plain PPO
at the default rate first succeeded in batch four and collected 14
successful episodes in total. The five-batch success rate never reached
1%. The episodic run first succeeded in batch one, reached 10% at 6m04s
and 90% at 11m07s. [Another training seed](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30763168)
also succeeded in batch one but took 19m31s to reach 90%. With the lower
learning rate, plain PPO reached 90% at 12m31s and episodic at 18m16s.
These are first crossings during noisy collection. A rollout window can
subsequently fall below the threshold.

Use the timing chart or `discovery.csv` in the study directory for the
batch times, cumulative active steps and unreached thresholds. The input
`snellius-batches.csv` projects iteration, elapsed seconds, active steps,
skips, grasp, success and drawer opening from each job's `train.jsonl`.
The report also reads the two matched desktop training logs. Use the
matched evaluation results separately for performance without action noise.

## Evidence

Run `python -m research.visual_report` to rebuild
`outputs/curiosity-study/index.html` and `discovery.csv` from the saved
study. The offline inputs in `outputs/curiosity-study/` include
`snapshot.json`, `runs.json`, the job and batch CSVs, and replay subfolders.
Keep the two desktop logs in `outputs/policies/` and the video, poster and
downloads beside the report. These local artifacts are excluded from Git.

The report pairs A100
supervision changes with their controls and records where the hardware
differed. See `jobs.csv` and `desktop.csv` there for exact commands.
The replay JSON files for the comparison above are in `blindLocal/`,
`blindHold/`, `confirmHold1/` and `confirmHold2/`. For a video, run
`python -m src.eval --run "$second" --checkpoint final.pt --lift policy`
followed by `python -m src.video --folder "$second/eval_drawer_final_7849_dr0_lift_policy"`.
