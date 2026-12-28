"""Simple English and 24 physical requests on the wrist desk.

Run from the repository root with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
Use the transfer study environment. Only text needs Transformers. Use --local
on that step for the two pinned snapshots in dataset.embed.BACKBONES.
The speaker check reads the committed corpus. Both training and evaluation
start at the usual home pose with small jitter and an open jaw. Items vary
in position and yaw, trays vary in position. Lighting is fixed and the desk
has no decorative clutter. Actions are clipped without added noise. There
are no forced slips, rejected grasps, target jumps or visual interventions.

    python -m mini_workbench.everyday.text
    python -m mini_workbench.everyday.fit --workers 8
    python -m mini_workbench.everyday.score --workers 6
    python -m mini_workbench.everyday.analogy
    python -m mini_workbench.everyday.progress
    python -m mini_workbench.everyday.summary
    python -m mini_workbench.everyday.execution --workers 8
    python -m mini_workbench.everyday.confirm

The clean capacity study only needs the text cache from the first step.
These commands reproduce the paired study, the five longer runs and the
offline stop studies. Pass --prior outputs/everyday to capacity only if
the historical extended weights from e6f4c88 are available for rescoring.

    python -m mini_workbench.everyday.capacity --workers 10
    python -m mini_workbench.everyday.curves
    python -m mini_workbench.everyday.completion
    python -m mini_workbench.everyday.decision
    python -m mini_workbench.everyday.support

The last two commands use the frozen capacity actors. Run decision before
support. See research/language_capacity_report.md for the study design.
The capacity files live in research/everyday_capacity and the corresponding
weights in outputs/everyday/clean/capacity. Each stop model is specific to
one actor, training seed and omission. Detector is advisory and CPU-only.
For a new batch of n prompts on the matching simulation actor, call once

    detector = decision.Detector.load(job, head="veto", budget="fixed", n=n)

After each single-frame forward pass, before applying the action, call

    score, fired = detector.step(out, proprio, text)

Here out is the policy Output, proprio has shape [n,1,8] and text holds
the [n,24] dense goal directions. Start a new detector for each batch.
A timeout is a separate outcome. Neither this monitor nor any experiment
in this package sends commands to hardware.

Text embeddings remain in outputs/everyday. The clean study writes its
actors under outputs/everyday/clean and CSVs in its tables subdirectory.
Use commit e6f4c88 to reproduce the historical research/everyday tables.
Each row with omit=2..5 leaves out one tray
placement, in sponge-left, sponge-right, brick-left, brick-right order.
Wide and extended also exclude the same binding for carry and beside.
Rotate changes which carry and beside bindings are excluded. Heldout is
specific to each task and fit. The seed identifies a training replicate.
Layout identifies a bank of 64 initial scenes reused across all fits.

Data dictionary
---------------
requests gives the task, split, source and text. The train bank is the
candidate pool before exclusions. Literal uses the first candidate for
an omitted task. Speaker uses filtered synthetic authors from a prior study.
runs records training sizes and host-dependent durations, excluding text
embedding and evaluation. Teacher checks feasibility with privileged state.
Language counts exact and per-field matches out of n distinct requests
per fit. A literal on a supported task is a training example.

commands counts trials. Win requires physical success by action 40. End
requires current success after 40. Lost counts any lapse within eight
steps of the first win. Grasp, lift, released and wrong count episodes
with those events up to first success, irreversible failure or deadline.
Wrong means lifting the other object to 50 mm. Opposite is motion at least
halfway in the wrong lateral direction, meaningful for tray tasks only.
Fire is the first run of three p_done values above 0.90, valid checks the
current state at that instant and early counts signals before any success.

pairs requires both requests to succeed on matching ordinary starts, at
any point (both) or at the deadline (end).

analogy supplies privileged composed or ideal directions. Cosine compares
that direction with the eight ordinary text directions. Progress replays
two practice budgets. Raised is a disqualifying rise while gripping, over
is reaching the destination during an elevated carry, lowered samples a
loaded gripper there at or below 40 mm after lift, and valid_release
requires an accepted deposit before settling. These events need not all
occur on the same attempt. The seeds table pools both layout banks and all omissions
within each treatment, action, split and training seed. Texts and correct
count the corresponding offline predictions once per fit, without layouts.

The execution subdirectory covers three new policies at the extended budget.
The runs table names the source reader and motor method. The remaining names
denote the tested policy including any inference-time memory, with metric
using the motion weights and focus using the combined weights. All use
the extended reader from language.csv.
The commands and pairs schemas match the main study. Confirm
repeats ordinary tests on two new banks with the original extended policy
as a paired reference. Decoded
marks exact reader classification on the prompt actually used. Gained and
lost_vs_baseline count opposite outcomes on the same trial. Accepted means
valid_release. The execution seeds table pools those counts within seed.
Call confirm.summarize() to regenerate it using the confirmation CSV alone.
"""
