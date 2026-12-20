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
No geometry regression loss is used. The [episodic bonus](../src/visual_curiosity.py)
uses only the distance to earlier wrist views in the same episode in a
frozen random feature space. Episode boundaries reset this memory.
The task gives no bonus for any particular object or direction of movement.

## Reproduce the desktop run

Use the `codex/visual-curiosity` study checkout. The training code was
published at `c31e750`. The [recipe](../conf/recipe/drawer_visual.yaml)
added in `59dd280` resolves to the same settings. The parent here is
the local global-spread lift GRU. The decoder starts fresh in stage one.
Use new output directories when the original runs are already present.

```bash
parent=outputs/policies/lift-global32-drive-s31951
first=outputs/policies/visual-reproduction
second=outputs/policies/visual-reproduction-hold

python -m src.train --run "$first" +recipe=drawer_visual \
  lift.seed=31951 lift.seconds=1200 lift.init_checkpoint="$parent/final.pt"
python -m src.train --run "$second" +recipe=drawer_visual \
  lift.init_checkpoint="$first/final.pt" lift.init_decoder="$first/segmentation.pt" \
  lift.drawer.experiment=retain lift.drawer.curiosity.method=none \
  lift.ppo.init_spread_multiplier=1 lift.ppo.lr=0.00008 lift.ppo.final_lr=0.00003 \
  lift.hold_ticks=30 lift.seed=76853 lift.seconds=600
python -m research.drawer_audit --seed 182683 --worlds 1024 --solver-factor 4 \
  --out outputs/curiosity-study/reproduction "$first" "$second"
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

## Evidence

Run `python -m research.visual_report` with the local study evidence to
rebuild `outputs/curiosity-study/index.html`. The report pairs A100
supervision changes with their controls and records where the hardware
differed. See `jobs.csv` and `desktop.csv` there for exact commands.
The replay JSON files for the comparison above are in `blindLocal/`,
`blindHold/`, `confirmHold1/` and `confirmHold2/`. For a video, run
`python -m src.eval --run "$second" --checkpoint final.pt --lift policy`
followed by `python -m src.video --folder "$second/eval_drawer_final_7849_dr0_lift_policy"`.
