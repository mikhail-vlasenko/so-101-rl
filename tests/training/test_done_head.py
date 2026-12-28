"""CPU checks for causal advisory Done stopping and episode scoring."""
from types import SimpleNamespace

import pytest
import torch

from src.metrics.episodes import Episodes, done_stop_events, first_event, scalars


def test_done_stop_events_handles_valid_false_miss_padding_and_streaks():
    # 4 worlds over 5 ticks:
    # W0: valid stop at tick 2 (truth True ticks 2..4, live ticks 1..4)
    # W1: false early stop at tick 1 (truth True ticks 3..5)
    # W2: never reaches threshold (miss / timeout)
    # W3: threshold only crossed on padded tick 5 (must be ignored -> miss)
    probs = torch.tensor([
        [0.20, 0.95, 0.10, 0.10],
        [0.92, 0.96, 0.85, 0.20],
        [0.95, 0.97, 0.89, 0.30],
        [0.96, 0.98, 0.80, 0.40],
        [0.99, 0.99, 0.70, 0.99],
    ])
    truth = torch.tensor([
        [False, False, False, False],
        [True, False, False, False],
        [True, True, True, False],
        [True, True, True, False],
        [True, True, True, True],
    ])
    live = torch.tensor([
        [True, True, True, True],
        [True, True, True, True],
        [True, True, True, True],
        [True, True, True, True],
        [False, True, True, False],
    ])
    stop, valid_stop, false_stop = done_stop_events(probs, truth, live, threshold=0.90, streak=1)
    assert stop.tolist() == [2, 1, 6, 6]
    assert valid_stop.tolist() == [True, False, False, False]
    assert false_stop.tolist() == [False, True, False, False]

    # With streak=3, W0 fires at tick 4 (valid, ticks 2-3-4 >= 0.9) and W1 fires at tick 3 (valid!).
    stop3, valid3, false3 = done_stop_events(probs, truth, live, threshold=0.90, streak=3)
    assert stop3.tolist() == [4, 3, 6, 6]
    assert valid3.tolist() == [True, True, False, False]
    assert false3.tolist() == [False, False, False, False]

    # Momentary dip breaks a 3-tick streak.
    dipped = probs.clone()
    dipped[2, 0] = 0.50
    stop_dip, valid_dip, _ = done_stop_events(dipped, truth, live, threshold=0.90, streak=3)
    assert stop_dip[0].item() == 6 and not valid_dip[0].item()


def test_episodes_scores_advisory_done_and_omits_undefined_precision():
    n, limit = 4, 4
    w = SimpleNamespace(
        horizon=2,
        recovery=SimpleNamespace(empty_rad=-0.1),
        ppo=SimpleNamespace(done_threshold=0.90, done_streak=1),
    )
    env = SimpleNamespace(
        w=w,
        machine=None,
        height=0.10,
        q=torch.zeros(n, 6),
        joints=list(range(6)),
        target=torch.zeros(n, 6),
        joint_limited=torch.zeros(n, 6, dtype=torch.bool),
        touch=torch.zeros(n, dtype=torch.bool),
        grasp=torch.zeros(n, dtype=torch.bool),
        free=torch.zeros(n, dtype=torch.bool),
        table_contact=torch.zeros(n, dtype=torch.bool),
        table_peak_n=torch.zeros(n),
        table_impulse_ns=torch.zeros(n),
        xyz=torch.zeros(n, 3),
    )
    ep = Episodes()
    # W0: valid stop at tick 2; W1: false stop at tick 1; W2 & W3: silent.
    prob_seq = [
        torch.tensor([0.1, 0.95, 0.1, 0.1]),
        torch.tensor([0.95, 0.95, 0.2, 0.2]),
        torch.tensor([0.95, 0.95, 0.3, 0.3]),
        torch.tensor([0.95, 0.95, 0.4, 0.4]),
    ]
    truth_seq = [
        torch.tensor([False, False, False, False]),
        torch.tensor([True, False, True, False]),
        torch.tensor([True, True, True, False]),
        torch.tensor([True, True, True, False]),
    ]
    for p, t in zip(prob_seq, truth_seq, strict=True):
        ep.record(env, torch.zeros(n, 6), done_prob=p, done_truth=t)
    won = torch.tensor([
        [False, False, False, False],
        [False, False, False, False],
        [True, False, True, False],
        [True, True, True, False],
    ])
    end = first_event(won)
    row = scalars(ep.score(env, end, end, limit))
    assert row["done_valid_stop"] == pytest.approx(0.25)
    assert row["done_false_stop"] == pytest.approx(0.25)
    assert row["done_precision"] == pytest.approx(0.50)

    # When zero advisory stops fire, done_precision is undefined and omitted.
    silent = Episodes()
    for t in truth_seq:
        silent.record(env, torch.zeros(n, 6), done_prob=torch.full((n,), 0.2), done_truth=t)
    silent_row = scalars(silent.score(env, end, end, limit))
    assert silent_row["done_valid_stop"] == 0.0
    assert silent_row["done_false_stop"] == 0.0
    assert "done_precision" not in silent_row
