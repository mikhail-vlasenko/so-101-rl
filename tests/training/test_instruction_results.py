"""Device trials add to the total but cannot end in a wrong-tray failure."""
import json

import pytest

from research.instructions import read


@pytest.mark.parametrize("study", ["combined", "interactions"])
def test_instruction_outcomes_cover_only_applicable_goals(tmp_path, study):
    cfg = dict(sort=dict(study=study), seed=241, eval_seed=7, hardware="A100", run_name="test")
    (tmp_path/"config.yaml").write_text(json.dumps(cfg))
    row = dict(iteration=1, seconds=5, steps=120, skipped_batches=0)
    (tmp_path/"train.jsonl").write_text(json.dumps(row)+"\n")
    # Two starts per goal, one wrong tray in eight placement trials.
    score = dict(sponge_hold_success=1, sponge_left_success=.5, sponge_right_success=1,
                 brick_hold_success=1, brick_left_success=1, brick_right_success=1,
                 wrong_tray=1/8, wrong_object=0, solver_limit=0,
                 all_goals=0, all_placements=.5, sample_all_goals=0)
    total, wins = 12, 11
    if study == "interactions":
        score.update(drawer_open_success=1, drawer_close_success=.5,
                     switch_high_success=0, switch_low_success=1, switch_high_touch=.5)
        total, wins = 20, 16
    score["successes"] = wins
    mean = dict(success=wins/total, terminal_failure=1/total, timeout=(total-wins-1)/total)
    metrics = dict(seed=7, checkpoint="final.pt", starts=2, worlds=total, history=[score],
                   conditions=dict(dr_off=dict(mean=mean, sample=mean)))
    folder = tmp_path/"eval_sort_final_7"
    folder.mkdir()
    (folder/"metrics.json").write_text(json.dumps(metrics))
    result = read(tmp_path, progress=False)
    assert result["wins"] == wins and result["wrong_tray"] == 1
    if study == "interactions":
        assert result["switch_high"] == 0 and result["switch_high_touch"] == 1
        assert result["drawer_close"] == 1 and result["timeout"] == 3
