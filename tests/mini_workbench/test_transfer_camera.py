"""Check RGB information boundaries with physical, paired counterfactuals."""

import numpy as np

from mini_workbench.transfer.camera import render
from mini_workbench.transfer.desk import Desk, layouts


def test_occluded_tray_identity_disappears():
    layout = layouts(1, np.random.default_rng(1)).take(np.zeros(2, int))
    layout.red[:] = [0, 1]
    env = Desk(layout, np.array([8, 8]))
    env.hand[:, :2] = 0
    env.hand[:, 2] = 140
    rgb, _ = render(env, True, True)
    assert not np.array_equal(rgb[0], rgb[1])
    env.hand[:] = [0, -60, 10]
    rgb, _ = render(env, True, True)
    assert np.array_equal(rgb[0], rgb[1])


def test_partial_component_does_not_become_a_confident_centroid():
    from mini_workbench.transfer.camera import (
        LEVELS,
        PALETTE,
        PIXELS,
        centers,
        quantize,
    )

    lookup = np.zeros((LEVELS, LEVELS, LEVELS), np.uint8)
    color = PALETTE[1].astype(np.uint8)
    lookup[tuple(quantize(color))] = 1
    frame = np.zeros((2, PIXELS, PIXELS, 3), np.uint8)
    frame[:, 15:17, 15:17] = color
    frame[1, 0, 15] = color
    hand = np.array([[20, 50, 120], [20, 50, 120]], "f")
    obs = centers(frame, hand, lookup, True, False)
    np.testing.assert_allclose(obs[0, 0], [0, 0, 1])
    np.testing.assert_allclose(obs[1, 0], [0, 0, 0])


def test_hidden_map_uses_only_past_position_and_motor_motion():
    from mini_workbench.transfer.camera import SCALE
    from mini_workbench.transfer.sensors import Sensor

    rng = np.random.default_rng(87)
    env = Desk(layouts(2, rng), np.array([8, 9]))
    s = Sensor("exact", True, "trays", 2)
    first = s.observe(env, rng)
    env.trays += 40
    env.hand[:, 0] += 12
    held = s.observe(env, rng, blank=np.ones(2, bool))
    np.testing.assert_array_equal(held[:, :2], 0)
    np.testing.assert_allclose(held[:, 2:, :2], first[:, 2:, :2] - [12 / SCALE, 0], atol=1e-6)
    assert (held[:, 2:, 2] < 1).all() and (held[:, 2:, 2] > 0).all()
    now = s.observe(env, rng)
    np.testing.assert_allclose(now[:, 2:, :2], held[:, 2:, :2] + 40 / SCALE, atol=1e-6)
    np.testing.assert_array_equal(now[:, 2:, 2], 1)


def test_variable_lens_preserves_desk_projection():
    from mini_workbench.transfer.camera import AXIS, projection

    hand = np.array([[0, 0, 100], [0, 0, 100]], "f")
    _, span = projection(hand, True, np.array([0.75, 1.25]))
    assert span[0] < span[1]
    # A pixel closer to the axis on the wider lens can encode the same point.
    np.testing.assert_allclose(span[0] * AXIS[18], span[1] * AXIS[17])


def test_camera_and_feedback_delay_are_independent_and_do_not_delay_command():
    from mini_workbench.transfer.sensors import Delay

    lag = Delay(np.array([True, False, True]), np.array([False, True, True]), ticks=2)
    for tick in range(5):
        obs = np.full((3, 4, 3), tick)
        state = np.full((3, 8), tick)
        lag.apply(obs, state)
        seen = max(0, tick - 2)
        np.testing.assert_array_equal(obs[:, 0, 0], [seen, tick, seen])
        np.testing.assert_array_equal(state[:, 3], [tick, seen, seen])
        np.testing.assert_array_equal(state[:, 4:], tick)


def test_neutral_pixel_input_has_no_calibrated_positions_or_target_labels():
    from mini_workbench.transfer.pixels import patches
    from mini_workbench.transfer.sensors import Sensor, motor

    rng = np.random.default_rng(971)
    layout = layouts(1, rng).take(np.zeros(2, int))
    env = Desk(layout, np.array([2, 5]), width_grip=True)
    env.hand[:] = [0, 0, 140]
    sensor = Sensor("pixels", False, "gru", 2)
    observed = sensor.observe(env, rng)
    rgb, mask = render(env, True, False)
    np.testing.assert_array_equal(observed, patches(rgb))
    np.testing.assert_array_equal(observed[0], observed[1])
    trays = patches(mask) == 5
    assert trays.any()
    assert (sensor.labels[trays] == 3).all()
    assert sensor.labels.max() == 3
    env.hand[0, 0] += 1
    env.jaw[0] -= 0.01
    measured = motor(env, np.zeros((2, 4)))
    np.testing.assert_array_equal(measured[0], measured[1])
