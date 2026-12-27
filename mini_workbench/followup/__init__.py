"""Local dense-language and completion study on the variable-grip wrist desk.

Run from the repository root in the transfer study environment. Add --local
to bank and variety to reuse the BGE snapshot at outputs/transfer/bge.
Otherwise those two steps load the pinned BGE revision from Hugging Face.
Only those steps need Transformers. Set OMP_NUM_THREADS=1 for CPU workers.

    python -m mini_workbench.followup.bank
    python -m mini_workbench.followup.probe
    python -m mini_workbench.followup.variety
    python -m mini_workbench.followup.train --workers 9
    python -m mini_workbench.followup.score --workers 2
    python -m mini_workbench.followup.handoff
    python -m mini_workbench.followup.replay
    python -m mini_workbench.followup.summary

The optional historical reference needs the 20 rgb checkpoints from
research.transfer_contact. Run python -m mini_workbench.followup.reference
to regenerate reference.csv with exact and parsed inputs.

Keep caches and final weights in outputs/followup. Tables and the standalone
viewer go to research/language_followup. Only summary needs no trained weights
or cached features to reproduce its table from the committed counts.

Data dictionary
---------------
sentences lists the nested training order and the four reserved lexicons.
probes reports exact attribute matches and individual fields out of n.
first_frame scores the first unprefixed test frame in each lexicon.
contrast counts the fourth frame across four test prefaces. as_* counts
predicted verbs. variety holds sentence count fixed and changes base frames.
Its first_frame uses canonical nouns and novel counts the unseen aliases.

Join motor tables by run to runs. For the slot controls, input=exact is
the projected final command and input=text uses the matching full linear
reader. All other actors take text. Each commands row has 64 starts. clean
pairs each reserved phrasing with one layout, literal repeats training
frame zero across the same layouts (the omitted pairing is still unseen).
lexicon splits clean text by word group. distance splits the omitted task
by requested item range. controls changes the omitted task or matching hold.
Miss and tray signs share the layout seed. The two opaque colored patches
share location and size with table_patch. The blank control hides observations 5..10.

Motor events count through the first terminal or action 40. prefix counts
successful prerequisite touches. lost and regrasp look eight actions past
each win. Completion covers observations 0..40 including the initial frame,
also after failure or success. fp/neg and tp/pos are single-frame rates.
squared is summed Brier loss. calibration holds ten bins of width 0.1.
fire counts first debounced signals, valid checks truth then, early counts
signals before any success. lag sums ticks from first win to valid signal.
phases contains overlapping negative subsets. exposures counts distinct
starts, fired counts first signals on those ticks. Zero-exposure rows are
absent. See transfer.drops for deadlines. after40 divides by affected.

chaining scores two prompts on the same scene. held counts first-prompt
success, sent counts switches and valid requires a true hold at the switch.
All subsequent counts require valid. dropped counts losing the held item
before a credited release. clean requires delivery without that loss or
post-success instability. accepted requires a valid second signal too,
clean_accepted requires both. handoff uses another layout seed for the
loaded-start comparison. seeds pools both main banks and all four omissions
within seed, with 512 omitted starts, 1024 per two-command family, 1536
seen placements and 5120 total. Only ece and brier are rates in that table.
"""
