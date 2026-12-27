"""Simple English and 24 physical requests on the wrist desk.

Run from the repository root with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
Use the transfer study environment. Only text needs Transformers. Use --local
on that step for the two pinned snapshots in dataset.embed.BACKBONES.
The legacy comparison in score needs the 20 skip checkpoints built by
mini_workbench.followup.train. The speaker check reads the committed corpus.

    python -m mini_workbench.everyday.text
    python -m mini_workbench.everyday.fit --workers 8
    python -m mini_workbench.everyday.score --workers 6
    python -m mini_workbench.everyday.analogy
    python -m mini_workbench.everyday.progress
    python -m mini_workbench.everyday.summary
    python -m mini_workbench.everyday.execution --workers 8
    python -m mini_workbench.everyday.confirm

Reader caches and initial actors live in outputs/everyday. Execution weights
use outputs/frame, outputs/motion and outputs/combined. Summary needs only
committed CSVs from research/everyday. Each row with omit=2..5 leaves out one tray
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
any point (both) or at the deadline (end). Stress scores the original
omitted placement under each intervention. Slip uses the halfway clock
in transfer.drops. Use n for win40 and affected for after40, which allows
40 steps after each actual slip that occurred by the original deadline.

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
The commands, stress, slip and pairs schemas match the main study. Confirm
repeats ordinary tests on two new banks with the original extended policy
as a paired reference. Shift is the lateral tray displacement in mm. Decoded
marks exact reader classification on the prompt actually used. Gained and
lost_vs_baseline count opposite outcomes on the same trial. Accepted means
valid_release. The execution seeds table pools those counts within seed.
Call confirm.summarize() to regenerate it using the committed CSV alone.
"""
