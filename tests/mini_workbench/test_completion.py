"""Completion checks that do not need actor weights, text or pixel caches."""

import numpy as np
import pytest
import torch

from mini_workbench.completion import audit, chain, collect, guard, rim, traces
from mini_workbench.completion.models import GRID, Verifier, features
from mini_workbench.followup.bank import MOTOR_TASKS
from mini_workbench.followup.evaluate import Case, Gate
from mini_workbench.followup.train import Job
from mini_workbench.transfer.camera import render
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.desk import HOLD_TICKS, HORIZON, layouts
from mini_workbench.transfer.teacher import correction


def make(ids, kind="clean", alternate=None):
    n = len(ids)
    text = torch.zeros(n, 384)
    return traces.Stream(
        layouts(n, np.random.default_rng(81)),
        np.array(ids),
        text,
        text,
        np.full(n, kind),
        898,
        alternate=alternate,
    )


def test_paired_scene_straddles_containment_for_same_yaw_gripper_and_tray():
    env, xy = rim.paired_scene(724, [1, 5, 10] * 8)
    assert env.inside()[::2].all() and not env.inside()[1::2].any()
    for x in (xy, env.goal, env.layout.yaw, env.hand, env.jaw):
        np.testing.assert_array_equal(x[::2], x[1::2])
    np.testing.assert_allclose(
        np.abs(env.subject[::2] - env.subject[1::2]).sum(1), [2, 10, 20] * 8, atol=2e-5
    )
    rgb = render(env, True, False)[0]
    high = render(env, True, False, pixels=96)[0]
    # A native 3x render must agree at exactly coincident ray centers.
    np.testing.assert_array_equal(rgb, high[:, 1::3, 1::3])


def test_nudged_pair_identical_commands_and_valid_release_but_opposite_outcome():
    tasks = list(OMISSIONS) * 8
    a = make(tasks, "inside")
    b = make(tasks, "outside")
    for _ in range(HORIZON):
        action = correction(a.env)
        a.step(action)
        b.step(action)
        np.testing.assert_array_equal(a.env.hand, b.env.hand)
        np.testing.assert_array_equal(a.env.jaw, b.env.jaw)
    assert (a.env.placed & b.env.placed).all()
    assert a.env.win.all() and not b.env.win.any()


def test_one_tick_short_loss_preserves_aperture_but_cannot_count_as_hold():
    a, b = make([0, 1]), make([0, 1], "drop_hold")
    for env in (a.env, b.env):
        env.hand[:] = [0, 0, 100]
        env.held[:] = env.item
        env.jaw[:] = env.stall[env.row, env.item]
    for _ in range(HOLD_TICKS - 1):
        a.step(np.zeros((2, 4)))
        b.step(np.zeros((2, 4)))
    np.testing.assert_array_equal(a.env.jaw, b.env.jaw)
    assert (b.env.held == -1).all() and not b.env.complete.any()
    a.step(np.zeros((2, 4)))
    b.step(np.zeros((2, 4)))
    assert a.env.complete.all() and not b.env.complete.any()


def test_hindsight_recomputes_positives_and_negatives_on_same_actions():
    stream = make([0, 0, 2, 3], alternate=np.array([0, 1, 3, 2]))
    for _ in range(HORIZON):
        stream.step(correction(stream.env))
        np.testing.assert_array_equal(stream.env.obj, stream.alt.obj)
    assert stream.env.win.all()
    assert stream.alt.win.tolist() == [True, False, False, False]
    assert stream.alt.wrong[1] and stream.alt.opposite[2:].all()


@pytest.mark.parametrize("omit", OMISSIONS)
def test_validation_and_hindsight_exclude_the_omitted_pair(omit):
    j = Job("loaded", 201, omit)
    ids = np.repeat([i for i in MOTOR_TASKS if i != omit], 50)
    other = traces.other_requests(ids, omit, np.random.default_rng(10))
    assert not (ids == other).any() and omit not in other
    train = torch.zeros(14, 304, 1)
    extra = torch.zeros(14, 240, 1)
    extra[:, 192:] = 1
    s = traces.test_stream(j, train, extra, traces.DEV, collect.calibration_cases(omit))
    assert s.text.eq(1).all() and omit not in s.env.requests
    with pytest.raises(ValueError, match="omitted"):
        traces.test_stream(j, train, extra, traces.DEV, [Case(omit)])


def test_decisions_match_streaming_gate_including_signal_after_loss():
    p = np.array([[0.95, 0.95, 0.9, 0.99, 0.99, 0.99], [0, 0.91, 0.91, 0.91, 1, 1], [0] * 6])
    truth = np.zeros_like(p, bool)
    truth[0, 2:5] = True
    truth[1, 3:] = True
    gate = Gate(3)
    for t in range(6):
        gate.update(t, p[:, t], truth[:, t])
    ticks = audit.crossings(p, audit.FIXED)
    np.testing.assert_array_equal(ticks, gate.tick)
    result = audit.decisions(ticks, truth)
    assert result["valid"].tolist() == [False, True, False]
    assert not result["early"].any()
    assert result["fire"].tolist() == [True, True, False]


def test_threshold_budget_rejects_silent_misses_and_prefers_more_valid_stops():
    truth = np.zeros((100, 7), bool)
    truth[:80, 2:] = True
    p = truth.astype(float) * 0.91
    p[:40] *= 1.07
    p[-2:] = 0.85
    rule = audit.select(p, truth)["strict"]
    result = audit.decisions(audit.crossings(p, rule), truth)
    assert result["valid"].sum() == result["fire"].sum() == 80
    rule = audit.select(np.ones_like(p), truth)["strict"]
    assert (audit.crossings(p, rule) < 0).all()


def test_batched_switch_preserves_feedback_on_distinct_ticks_and_repeated_rows():
    first = make([0, 1])
    target = make([2, 4])
    timeline = []
    for _ in range(HORIZON):
        timeline.append((first.env.hand.copy(), first.env.held.copy(), first.prev.copy()))
        first.step(correction(first.env))
    choices = np.array([[0, 1], [0, 26], [1, 29]])
    second = chain.resume(first, target, choices)
    for i, (row, tick) in enumerate(choices):
        for actual, history in zip(
            (second.env.hand, second.env.held, second.prev), timeline[tick], strict=True
        ):
            np.testing.assert_array_equal(actual[i], history[row])
    assert not second.env.win.any()
    assert second.env.requests.tolist() == [2, 2, 4]


@pytest.mark.parametrize("name", list(GRID))
def test_verifier_is_causal_and_keeps_truth_out_of_deployable_features(name):
    cfg = GRID[name]
    inputs = traces.Inputs(*(torch.randn(3, 7, w) for w in (8, 64, 12, 28, 28, 16)))
    x = features(inputs, cfg)
    if name != "state":
        corrupted = inputs._replace(state=torch.full_like(inputs.state, torch.nan))
        torch.testing.assert_close(x, features(corrupted, cfg))
    net = Verifier(x.size(-1), cfg)
    z = torch.randn(3, 24)
    whole = net(x, z)[0]
    early = net(x[:, :3], z)[0]
    torch.testing.assert_close(whole[:, :3], early)


def test_chain_does_not_charge_drops_during_post_deadline_stability_check():
    for tick in (HORIZON - 1, HORIZON):
        stream = make([2])
        env = stream.env
        env.tick = tick
        env.held[:] = env.item
        env.hand[:, 2] = 90
        env.jaw[:] = env.stall[env.row, env.item]
        stream.step(np.array([[0, 0, 0, 1]], dtype="f"))
        assert env.held[0] == -1
        assert stream.first_loss[0] == (tick < HORIZON)


def test_blind_and_dot_readouts_keep_goal_out_of_physical_memory():
    x = torch.randn(2, 5, 36)
    z = torch.randn(2, 24)
    for name in ("blind", "dot", "reader_dot"):
        net = Verifier(x.shape[-1], GRID[name])
        positive, negative, neutral = (net(x, goal)[0] for goal in (z, -z, torch.zeros_like(z)))
        torch.testing.assert_close((positive + negative) / 2, neutral)
        if name == "blind":
            torch.testing.assert_close(positive, negative)


def test_guard_uses_nearest_tray_for_each_object_and_shares_detector():
    state = torch.zeros(1, 3, 16)
    state[..., -4:] = torch.tensor([[-2, -0.5, -2, 0], [1, -2, -1, -2], [-2, -2, 1, -2]])
    assert guard.targets(state).tolist() == [[[True, False], [False, True], [False, False]]]
    rgb = torch.randn(1, 3, 28)
    flipped = torch.cat(
        [rgb[..., 6:12], rgb[..., :6], rgb[..., 12:18], rgb[..., 23:], rgb[..., 18:23]], -1
    )
    torch.testing.assert_close(guard.objects(rgb).flip(-2), guard.objects(flipped))
    with torch.no_grad():
        net = guard.detector()
        np.testing.assert_allclose(
            guard.clearance_score(net, rgb), guard.clearance_score(net, flipped)
        )
