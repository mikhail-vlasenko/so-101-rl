"""Full preflight at a measured start, with no hardware access."""

import mujoco
import numpy as np
import pytest

from sysid import record_real as rec


START = np.array([2139, 1150, 3130, 2293, 1982, 1684])


@pytest.fixture(scope="module")
def path():
    model = mujoco.MjModel.from_xml_path(str(rec.DEFAULT_XML))
    jm = rec.load_joint_maps(model, rec.FOLLOWER_CALIBRATION_PATH)
    return rec.DrivePath(model, jm, rec.OmegaConf.load(rec.CONFIG_YAML).action_scale,
                         rec.load_trials(rec.REPO_ROOT)["sysid"]["endpoint_margin"])


def test_tuned_full_route(path):
    assert rec.N_INTERP == 10
    route = path.prepare(START, list(rec.TRAJECTORIES), lambda: False)
    assert len(route) == len(rec.TRAJECTORIES) + 1
    prev = START
    for segment in route:
        ticks = segment.packets[:, -1]
        assert np.max(np.abs(np.diff(np.vstack([prev, ticks]), axis=0))) <= path.limit
        prev = ticks[-1]
        print(segment.name, len(ticks), ticks.min(0), ticks.max(0))
    np.testing.assert_array_equal(prev, START)
    print("Duration", sum(len(s.packets) for s in route) * rec.SYSID_DT)


def test_reject_bad_start_and_stop_in_preflight(path):
    with pytest.raises(ValueError, match="Outside calibration"):
        path.prepare(np.zeros_like(START), ["sweep_shoulder_pan"], lambda: False)
    with pytest.raises(rec.Stopped):
        path.prepare(START, ["sweep_shoulder_pan"], lambda: True)
