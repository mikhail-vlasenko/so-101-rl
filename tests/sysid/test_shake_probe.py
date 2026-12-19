"""Contract tests for the shake-probe sweep profile (pure math, no hardware)."""

import numpy as np

from scripts.shake_probe import sweep_offset

A, V, DWELL = 150, 100.0, 2.0
DT = 0.005


def _profile(dwell_s: float) -> tuple[np.ndarray, np.ndarray]:
    period = 4 * A / V + 2 * dwell_s
    ts = np.arange(0, 2 * period, DT)
    return ts, np.array([sweep_offset(t, A, V, dwell_s) for t in ts])


def test_starts_at_zero_and_spans_full_range():
    _, offs = _profile(DWELL)
    assert offs[0] == 0
    assert offs.max() == A
    assert offs.min() == -A


def test_continuous_no_lunges():
    _, offs = _profile(DWELL)
    # per-sample jump bounded by the commanded slope (+1 raw for rounding)
    assert np.max(np.abs(np.diff(offs))) <= V * DT + 1


def test_dwells_at_extremes():
    ts, offs = _profile(DWELL)
    period = 4 * A / V + 2 * DWELL
    cycle = offs[ts < period]
    for extreme in (A, -A):
        t_at = np.sum(cycle == extreme) * DT
        assert abs(t_at - DWELL) < 0.05, (extreme, t_at)


def test_zero_dwell_is_plain_triangle():
    ts, offs = _profile(0.0)
    assert offs[0] == 0
    assert offs.max() == A
    assert offs.min() == -A
    # strictly no flat segments longer than the rounding plateau
    longest_flat = max(
        len(list(g)) for g in np.split(offs, np.where(np.diff(offs) != 0)[0] + 1)
    )
    assert longest_flat * DT < 0.1


def test_trial_returns_to_start_and_respects_peak_speed():
    from scripts.shake_probe import trial_legs, trial_offset

    for shape, factor in (("triangle", 1.0), ("smooth", 1.875)):
        q = A / V * factor
        end = 4 * q + 2 * DWELL
        times = np.arange(0, end + 1, DT)
        legs = trial_legs(A, V, DWELL, shape, 0)
        values = np.array([trial_offset(t, legs, shape) for t in times])
        assert values[0] == values[-1] == 0
        assert values.max() == A and values.min() == -A
        assert np.all(values[times >= end] == 0)
        assert np.max(np.abs(np.diff(values))) <= V * DT + 1
        assert np.all(values[(times >= q) & (times < q + DWELL)] == A)
        assert np.all(values[(times >= 3*q + DWELL) & (times < 3*q + 2*DWELL)] == -A)


def test_soft_stop_keeps_cruise_speed_and_tapers_all_three_arrivals():
    from scripts.shake_probe import trial_legs, trial_offset

    for amplitude in (400, 50):
        speed = 650
        legs = trial_legs(amplitude, speed, 1.2, "soft_stop", 0.26)
        t = 0.0
        for start, end, duration, ramp in legs:
            local = np.linspace(0, duration, 1001)
            path = np.array([trial_offset(t + u, legs, "soft_stop") for u in local])
            assert path[0] == start and path[-1] == end
            assert np.all(np.abs(np.diff(path)) <= speed * local[1] + 1)
            if start != end:
                assert 0 < ramp <= duration
                assert np.all(np.diff(path) * np.sign(end - start) >= 0)
                cruise = local < duration - ramp
                assert np.all(np.abs(np.abs(path[cruise] - start) - speed * local[cruise]) <= 0.501)
                assert abs(trial_offset(t + duration - 0.02, legs, "soft_stop") - end) <= 1
            else:
                assert duration == 1.2 and np.all(path == start)
            t += duration
        assert trial_offset(t + 0.5, legs, "soft_stop") == 0
        if amplitude == 400:
            assert np.isclose(t, 4 * amplitude / speed + 2 * 1.2 + 3 * 0.13)


def test_stop_holds_fresh_position_instead_of_finishing_trial(monkeypatch, tmp_path):
    import signal
    import sys
    from scripts import shake_probe as probe

    start = np.array([2310, 1042, 3137, 2283, 1979, 1684])
    measured = start.copy()
    writes = []
    handlers = {}

    class Bus:
        def __init__(self, port, servo_ids):
            self.servo_ids = servo_ids

        def connect(self):
            pass

        def read_all(self):
            return measured.copy()

        def start_hold(self, raw, kp, dz, limit, speed, accel, should_stop):
            np.testing.assert_array_equal(raw, start)
            assert not should_stop()

        def read_pos_speed(self, sid):
            if writes[-1][0] > start[0]:
                measured[0] = start[0] - 3
                handlers[signal.SIGINT](signal.SIGINT, None)
            return measured[0], 0

        def write_all(self, raw, speed, accel):
            writes.append(raw.copy())

        def close(self):
            pass

    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.update({sig: fn}))
    monkeypatch.setattr(probe, "ServoBus", Bus)
    monkeypatch.setattr(probe, "REPO_ROOT", tmp_path)
    for folder in ("so101", "conf"):
        (tmp_path / folder).symlink_to(probe.FOLLOWER_CALIBRATION_PATH.parents[1] / folder)
    monkeypatch.setattr(sys, "argv", ["probe", "--mode", "trial", "--sweep-range", "50"])
    assert probe.main() == 0
    assert not writes
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--execute"])
    assert probe.main() == 0
    assert writes[-2][0] > start[0]
    np.testing.assert_array_equal(writes[-1], measured)
    csv, = (tmp_path / "rollouts").glob("*.csv")
    assert "stopped=1" in csv.read_text().splitlines()[0]
