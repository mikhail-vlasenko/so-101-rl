"""Cross-task outcome and cutoff contracts with no simulator dependencies."""
from types import SimpleNamespace

import pytest
import torch

from src.metrics.episodes import Episodes, first_event, scalars
from src.metrics.schema import Milestones
from src.policy.settings import config
from src.tasks.sponge_machine import Schedule
from src.training.curriculum import Curriculum


def outcomes(first, end, rehearsal, short=2, limit=4):
    n = len(first)
    env = SimpleNamespace(w=SimpleNamespace(horizon=short, recovery=SimpleNamespace(empty_rad=.05)),
                          height=.1, machine=SimpleNamespace(rehearsal=torch.tensor(rehearsal)),
                          joints=[0, 1], target=torch.zeros(n, 2), q=torch.ones(n, 2))
    trace = Episodes()
    for tick in range(1, limit+1):
        # A strike and saturated commands after termination must not count.
        late = torch.tensor(end) < tick
        env.table_contact = late
        env.joint_limited = late[:, None].expand(n, 2)
        env.table_peak_n = 10*late.float()
        env.table_impulse_ns = late.float()
        env.touch = env.grasp = env.free = late
        env.xyz = torch.zeros(n, 3)
        trace.record(env, 2*env.joint_limited.float())
    return scalars(trace.score(env, torch.tensor(first), torch.tensor(end), limit))


def test_wrong_delivery_timeout_and_rehearsal_do_not_shorten_success_time():
    # Two wins at ticks 2 and 4, one wrong tray, one timeout and an easy rehearsal.
    row = outcomes([2, 4, 5, 5, 1], [2, 4, 1, 5, 1], [False]*4+[True])
    assert row["success"] == .5 and row["short"] == .25
    assert row["time_to_success_fraction"] == .75
    assert row["timeout"] == row["terminal_failure"] == .25
    for key in ("table_rate", "table_impulse_ns", "table_peak_p95_n", "action_saturation",
                "action_delta", "joint_limit_rate", "touch", "grasp", "pickup"):
        assert row[key] == 0


def test_no_success_is_not_an_instant_success():
    row = outcomes([5, 5], [1, 5], [False, False])
    assert row["terminal_failure"] == row["timeout"] == .5
    assert "time_to_success_fraction" not in row
    assert first_event(torch.tensor([[False, True], [False, True]])).tolist() == [3, 1]


def test_sustained_milestones_ignore_early_curriculum_success():
    milestones = Milestones(dict(task="lift", curriculum_type="staged", curriculum={"window_updates": 2}))
    for i, (progress, rate) in enumerate([(0., 1.), (.5, 1.), (1., .4), (1., .6), (1., 1.), (1., 1.)]):
        milestones.observe(dict(steps=i*100, seconds=i*2, success=rate, curriculum_progress=progress))
    assert milestones.summary == {"progress/steps_to_50": 300, "progress/seconds_to_50": 6,
                                  "progress/steps_to_90": 500, "progress/seconds_to_90": 10}


def test_progress_tracks_active_schedule_and_omits_fixed_conditions():
    w = config(["recipe=staged"]).lift
    lift = Curriculum(w)
    assert lift.position(0.) == dict(curriculum_progress=0., stage="workspace")
    assert lift.position(.5) == dict(curriculum_progress=.5, stage="ramp")
    assert lift.position(1.) == dict(curriculum_progress=1., stage="target")
    w = config(["recipe=single_tray", "lift.machine.window_updates=1"]).lift
    schedule = Schedule(w.machine)
    assert schedule.progress == 0
    assert schedule.observe(1.) and schedule.progress == 1
    w.machine.advance = False
    assert Schedule(w.machine).progress is None
    w = config(["recipe=sponge_machine", "lift.machine.window_updates=1", "lift.machine.rule_updates=2"]).lift
    schedule = Schedule(w.machine)
    history = [schedule.progress]
    for _ in range(12):
        schedule.observe(1.)
        history.append(schedule.progress)
    assert history == sorted(history)
    assert history[0] == 0 and history[-1] == pytest.approx(1.)


def test_contact_tail_and_control_units_use_live_motor_samples():
    n = 20
    env = SimpleNamespace(w=SimpleNamespace(horizon=1, recovery=SimpleNamespace(empty_rad=.1)),
                          height=.2, machine=None, joints=[0, 1], target=torch.zeros(n, 2),
                          q=torch.ones(n, 2), xyz=torch.zeros(n, 3),
                          joint_limited=torch.zeros(n, 2, dtype=torch.bool))
    env.joint_limited[:, 0] = True
    env.touch = env.grasp = env.free = torch.ones(n, dtype=torch.bool)
    env.table_peak_n = torch.arange(n).float()
    env.table_impulse_ns = env.table_peak_n*.01
    env.table_contact = env.table_peak_n > 0
    trace = Episodes()
    trace.record(env, torch.zeros(n, 2))
    env.target.fill_(1)
    trace.record(env, torch.full((n, 2), 1.5))
    ticks = torch.full((n,), 2)
    row = scalars(trace.score(env, ticks, ticks, 2))
    assert row["table_peak_p95_n"] == 18
    assert row["table_impulse_ns"] == pytest.approx(.19)
    assert row["joint_limit_rate"] == row["tracking_error_rad"] == .5
    assert row["action_magnitude"] == row["action_saturation"] == .5
    assert row["action_delta"] == 1


def test_instruction_replays_pool_outcomes_and_stop_at_wrong_tray():
    # One early win, one late win, one wrong tray and one timeout.
    env = SimpleNamespace(w=SimpleNamespace(horizon=2, recovery=SimpleNamespace(empty_rad=.1)),
                          height=.1, machine=None, joints=[0, 1], target=torch.zeros(2, 2),
                          q=torch.ones(2, 2), xyz=torch.zeros(2, 3),
                          joint_limited=torch.zeros(2, 2, dtype=torch.bool))
    trace = Episodes()
    end = torch.tensor([2, 4, 1, 5])
    for deadlines in end.chunk(2):
        for tick in range(1, 5):
            env.table_contact = deadlines < tick
            env.table_peak_n = env.table_impulse_ns = env.table_contact.float()
            env.touch = env.grasp = env.free = env.table_contact
            trace.record(env, env.target)
    trace.pool_repeats(4, 2)
    scores = scalars(trace.score(env, torch.tensor([2, 4, 5, 5]), end, 4))
    assert scores["success"] == .5 and scores["short"] == .25
    assert scores["time_to_success_fraction"] == .75
    assert scores["timeout"] == scores["terminal_failure"] == .25
    assert scores["table_rate"] == scores["touch"] == 0.
