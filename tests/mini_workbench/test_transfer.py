"""Physical contracts for the local wrist-transfer proxy."""

import numpy as np

from mini_workbench.transfer.commands import COMMANDS
from mini_workbench.transfer.desk import HORIZON, Desk, layouts
from mini_workbench.transfer.teacher import correction


def test_demonstrator_can_execute_all_commands():
    ids = np.arange(len(COMMANDS)).repeat(128)
    env = Desk(layouts(len(ids), np.random.default_rng(321)), ids)
    for _ in range(HORIZON):
        env.step(correction(env), np.zeros(len(ids)), 0)
    assert env.win.all(), np.bincount(ids[~env.win])
    assert not env.disturbed.any()


def test_rejected_grip_and_loss_allow_recovery():
    ids = np.tile(np.arange(2, 6), 64)
    for event in (1, 2, 3, 4):
        env = Desk(layouts(len(ids), np.random.default_rng(1234)), ids)
        for _ in range(HORIZON):
            env.step(correction(env), np.full(len(ids), event), 44)
        assert env.intervened.all()
        assert env.win.mean() > 0.90, (event, env.win.mean())
        if event in (2, 3):
            assert (env.attempts[env.win] >= 2).all()


def test_strict_release_and_retraction():
    from mini_workbench.transfer.desk import SETTLE

    # All object centers are over the bin. Row 1 has a corner outside.
    ids = np.full(4, 2)
    env = Desk(layouts(4, np.random.default_rng(98)), ids)
    env.hand[:, :2] = env.goal
    env.hand[1, 0] += 30
    env.hand[:, 2] = 30
    env.jaw[:] = 0.42
    env.held[:] = 0
    env.lift[:] = True
    env.elevated[:] = True
    env.elevated[3] = False
    action = np.zeros((4, 4), "f")
    action[:2, 3] = 1
    action[3, 3] = 1
    env.step(action, np.zeros(4), 0)
    assert env.center.all()
    assert env.over.tolist() == [True, False, True, False]
    assert env.placed.tolist() == [True, False, False, False]
    for _ in range(SETTLE + 1):
        env.step(action, np.zeros(4), 0)
    assert not env.win.any()
    action[:, 2] = 1
    for _ in range(SETTLE + 2):
        env.step(action, np.zeros(4), 0)
    assert env.win.tolist() == [True, False, False, False]


def test_wrong_object_lift_ends_rollout():
    env = Desk(layouts(1, np.random.default_rng(77)), np.array([0]))
    env.hand[0, :2] = env.obj[0, 1]
    env.hand[0, 2] = 3
    env.jaw[0] = 0.6
    env.step(np.array([[0, 0, 0, -1]]), np.zeros(1), 0)
    assert env.held[0] == 1 and not env.done[0]
    for _ in range(3):
        env.step(np.array([[0, 0, 1, -1]]), np.zeros(1), 0)
    assert env.done[0] and env.wrong[0] and not env.win[0]


def test_identical_layout_across_commands():
    from mini_workbench.transfer.sensors import Sensor, motor

    rng = np.random.default_rng(321)
    table = layouts(8, rng).take(np.tile(np.arange(8), 2))
    env = Desk(table, np.repeat([2, 5], 8))
    obs = Sensor("exact", False, "none", 16).observe(env, rng)
    proprio = motor(env, np.zeros((16, 4)))
    np.testing.assert_array_equal(obs[:8], obs[8:])
    np.testing.assert_array_equal(proprio[:8], proprio[8:])
    assert not np.array_equal(env.goal[:8], env.goal[8:])


def test_sustained_hold_rejects_a_pass_through_and_an_off_center_hold():
    env = Desk(layouts(3, np.random.default_rng(137)), np.zeros(3, int), strict_hold=True)
    env.hand[:] = [0, 0, 96]
    env.hand[1, 0] = 80
    env.held[:] = 0
    env.jaw[:] = 0.42
    actions = np.zeros((3, 4), "f")
    for _ in range(6):
        env.step(actions, np.zeros(3), 0)
    assert not env.win.any()
    actions[2, 3] = 1
    for _ in range(9):
        env.step(actions, np.zeros(3), 0)
    assert env.win.tolist() == [True, False, False]
    assert env.released[2]


def test_tray_shift_requires_a_placement_and_moves_only_the_requested_tray():
    from mini_workbench.transfer.desk import CLOSED, LIFT

    env = Desk(layouts(4, np.random.default_rng(91)), np.array([0, 1, 2, 3]))
    env.held[:] = env.item
    env.jaw[:] = CLOSED
    env.hand[:, 2] = LIFT
    initial = env.trays.copy()
    env.step(np.zeros((4, 4)), np.array([4, -4, 4, -4]), 44)
    assert env.intervened.tolist() == [False, False, True, True]
    initial[2, 0, 0] += 44
    initial[3, 1, 0] -= 44
    np.testing.assert_array_equal(env.trays, initial)


def test_grasp_uses_new_distance_and_nearest_item_after_a_low_sweep():
    env = Desk(layouts(3, np.random.default_rng(92)), np.zeros(3, int))
    env.hand[:] = [-30, 0, 5]
    env.obj[:] = [[16, 0], [-100, 30]]
    # The second row pushes an item into reach. In the third row the
    # originally more distant brick becomes the only reachable item.
    env.obj[1, 0] = [-25, 0]
    env.obj[2, 1] = [-25, 0]
    env.jaw[:] = 0.6
    env.step(np.tile([1, 0, 0, -1], (3, 1)), np.zeros(3), 0)
    assert env.obj[0, 0, 0] > 17
    assert env.held.tolist() == [-1, 0, 1]
    assert env.empty.tolist() == [True, False, False]
