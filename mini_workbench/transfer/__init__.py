"""Local 2.5D transfer study, independent of MuJoCo and hardware.

The fast path is camera followed by runs ladder and checks ladder. For the
complete study, build the frozen text caches with phrases, parse --cache and
verbs --cache, then run python -m mini_workbench.transfer from the repo root.

desk owns state and outcomes. sensors builds actor observations. teacher
labels trajectories only in learn. runs defines the fixed comparison grids.
checks and targeted interventions reload the final weights for evaluation.
archive exports the raw event counts described in research/transfer_report.md.
"""
