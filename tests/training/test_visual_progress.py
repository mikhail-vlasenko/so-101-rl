"""Batch resolution, trailing windows and censored drawer results."""
import pytest

from research.visual_progress import summarize


def batches(rates):
    return [dict(iteration=i, success=r, seconds=i*4, steps=i*100, skipped_batches=0)
            for i, r in enumerate(rates, start=1)]


def test_one_success_never_means_complete_learning():
    summary, curve = summarize("example", "desktop", batches([0, 1/256, 0, 0, 0, 0, 0]))
    assert (summary["first_batch"], summary["first_batch_end_s"], summary["first_batch_end_steps"]) == (2, 8, 200)
    assert summary["wins_total"] == 1
    assert summary["t1_s"] is None
    assert curve == [[20, 1], [24, 1], [28, 0]]


def test_threshold_needs_a_full_window_and_can_be_lost():
    summary, _ = summarize("test", 123, batches([0, 1, 1, 1, 1, .5, 0, 0, 0, 0, 0]))
    assert summary["t50_s"] == 20
    assert summary["t90_s"] == 24
    assert summary["t90_steps"] == 600
    assert summary["last_window_pct"] == 0
    assert summary["peak_window_pct"] == 90


def test_no_success_is_censored_and_incomplete_logs_are_rejected():
    history = batches([0]*8)
    summary, _ = summarize("test", 123, history)
    assert summary["first_batch_end_s"] is None
    assert summary["t10_s"] is None
    del history[4]
    with pytest.raises(ValueError, match="rollout order"):
        summarize("test", 123, history)
