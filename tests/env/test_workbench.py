"""CPU checks for generated scenes, contacts and goal-specific scoring."""
from itertools import product

import mujoco
import numpy as np
import pytest
from scipy.optimize import least_squares

from src.workbench import Goal, Monitor, generate, settings
from src.workbench.world import LAYOUTS, bounds, object_geoms


@pytest.fixture(scope="module")
def cfg():
    return settings()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_reproducible_goals_and_passive_resets(cfg, layout):
    first = generate(14, cfg, layout)
    second = generate(14, cfg, layout)
    assert first.goals == second.goals
    assert first.sources == second.sources
    np.testing.assert_array_equal(first.data.qpos, second.data.qpos)
    for seed in range(5):
        w = generate(seed, cfg, layout)
        assert len(w.goals) == len({g.encode() for g in w.goals}) >= 4
        m, d = w.model, w.data
        start = d.qpos.copy()
        monitors = [Monitor(w, g, cfg) for g in w.goals]
        for _ in range(80):
            mujoco.mj_step(m, d)
            for monitor in monitors:
                result = monitor.step()
                assert not result.earned and not result.success
        owners = {g: name for name in w.sources for g in object_geoms(m, name)}
        supports = {(name, m.geom("floor" if src == "table" else w.supports[src].geom).id)
                    for name, src in w.sources.items()}
        assert {(owners[a], b) if a in owners else (owners[b], a)
                for a, b in (c.geom for c in d.contact)} == supports
        for name in w.sources:
            joint = m.body_jntadr[m.geom_bodyid[w.geom(name)]]
            idx = m.jnt_qposadr[joint]
            np.testing.assert_allclose(d.qpos[idx:idx+3], start[idx:idx+3], atol=.001)


def test_search_contents_out_of_view(cfg):
    for seed in range(12):
        w = generate(seed, cfg, "search")
        cam = w.data.camera("wrist")
        tangent = np.tan(np.deg2rad(cfg.lift.fovy/2))
        for name in w.sources:
            center, half = bounds(w.model, w.data, object_geoms(w.model, name))
            xyz = center + np.array(list(product([-1, 1], repeat=3))) * half
            local = (xyz-cam.xpos) @ cam.xmat.reshape(3, 3)
            assert any(np.all(sign*local[:, axis] > -local[:, 2]*tangent)
                       for sign in (-1, 1) for axis in (0, 1))


def test_drawer_credit_tracks_requested_object_once(cfg):
    w = generate(0, cfg, "retrieve")
    hidden, loose = sorted(w.sources, key=w.sources.get)
    assert w.sources[hidden] == "drawer"
    relevant = Monitor(w, Goal("hold", hidden), cfg)
    unrelated = Monitor(w, Goal("hold", loose), cfg)
    opening = Monitor(w, Goal("open", "drawer"), cfg)
    with pytest.raises(ValueError, match="unavailable"):
        Monitor(w, Goal("inside", loose, "drawer"), cfg)
    for position in [cfg.lift.drawer.travel_m, 0., cfg.lift.drawer.travel_m]:
        # Move the contents together with the drawer at each test snapshot.
        body = w.model.geom_bodyid[w.geom(hidden)]
        w.data.joint(int(w.model.body_jntadr[body])).qpos[0] += position-w.data.joint("drawer_slide").qpos[0]
        w.data.joint("drawer_slide").qpos[0] = position
        mujoco.mj_step(w.model, w.data)
        first = not relevant.earned
        assert relevant.step().reward == (cfg.workbench.reward.open if first else 0)
        assert unrelated.step().reward == 0
        assert not opening.step().success
    with pytest.raises(ValueError, match="exactly once"):
        opening.step()
    for _ in range(opening.required-1):
        mujoco.mj_step(w.model, w.data)
        result = opening.step()
    assert result.success and result.earned == ("complete",)


def reach(w, center):
    """Kinematic check only. No path, finger orientation or grasp guarantee."""
    m, d = w.model, w.data
    joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]

    def residual(q):
        d.qpos[joints[:4]] = q
        mujoco.mj_kinematics(m, d)
        return d.site("gripperframe").xpos-center

    pose = least_squares(residual, d.ctrl[:4], bounds=m.actuator_ctrlrange[:4].T)
    assert np.linalg.norm(residual(pose.x)) < .001


@pytest.mark.parametrize("layout", LAYOUTS)
def test_reach_object_and_support_centers(cfg, layout):
    w = generate(14, cfg, layout)
    m, d = w.model, w.data
    if "drawer" in w.supports:
        reach(w, d.geom("pull_bar").xpos.copy())
        slide = d.joint("drawer_slide").qpos
        for obj, source in w.sources.items():
            if source == "drawer":
                body = m.geom_bodyid[w.geom(obj)]
                d.joint(int(m.body_jntadr[body])).qpos[0] -= cfg.lift.drawer.travel_m-slide[0]
        slide[0] = cfg.lift.drawer.travel_m
        mujoco.mj_forward(m, d)
    for obj in w.sources:
        reach(w, d.geom_xpos[w.geom(obj)].copy())
    for support in w.supports.values():
        reach(w, support.center(m, d)+[0., 0., support.rim+.035])


def pinch_above(w, center):
    """Pose a loaded pinch using the actual jaw geoms, away from the floor."""
    m, d = w.model, w.data
    joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[joints[4:]] = [0, .30]
    reach(w, center)
    d.act[:] = d.ctrl[:] = d.qpos[joints]
    rotation = d.body("gripper").xmat.reshape(3, 3)
    sponge = d.joint("cube_joint").qpos
    sponge[:3] = d.site("gripperframe").xpos
    mujoco.mju_mat2Quat(sponge[3:], (rotation @ np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])).ravel())


def test_grip_carry_release_and_settle(cfg):
    w = generate(1, cfg, "sort")
    m, d = w.model, w.data
    goal = Goal("inside", "sponge", "teal_tray")
    task = Monitor(w, goal, cfg)
    wrong = Monitor(w, Goal("inside", "sponge", "orange_tray"), cfg)
    other = Monitor(w, Goal("hold", next(n for n in w.sources if n != "sponge")), cfg)
    target = w.supports[goal.destination].center(m, d)
    pinch_above(w, target+[0., 0., .12])
    mujoco.mj_step(m, d)
    result = task.step()
    assert set(result.earned) == {"touch", "grasp", "lift", "carry"}
    assert not result.success and "carry" not in wrong.step().earned
    assert not other.step().earned

    # A monitor that never witnessed carriage sees the same final state.
    push = Monitor(w, goal, cfg)
    d.joint("cube_joint").qpos[:] = [*target[:2], target[2]+m.geom("cube_geom").size[2], 1, 0, 0, 0]
    d.qvel[:] = 0
    for _ in range(task.required+20):
        mujoco.mj_step(m, d)
        result = task.step()
        assert not wrong.step().success and not push.step().earned
    assert result.success and result.reward == 0
    assert {"release", "complete"} <= task.earned


def test_hold_needs_continuous_opposed_load(cfg):
    w = generate(2, cfg, "sort")
    task = Monitor(w, Goal("hold", "sponge"), cfg)
    pinch_above(w, [.21, 0., .13])
    m, d = w.model, w.data
    pose = d.qpos.copy()

    def sample(loaded):
        # Replay the same contact snapshot with and without a loaded moving jaw.
        d.qpos[:] = pose
        d.qvel[:] = 0
        if not loaded:
            d.joint("gripper").qpos[0] = .9
        mujoco.mj_step(m, d)
        return task.step()

    assert "lift" in sample(True).earned
    assert not sample(False).success
    for _ in range(task.required-1):
        assert not sample(True).success
    assert sample(True).earned == ("complete",)


def test_close_with_shaping_disabled():
    cfg = settings(["workbench.reward.handle=0"])
    w = generate(3, cfg, "arrange")
    task = Monitor(w, Goal("close", "drawer"), cfg)
    assert "drawer" not in w.sources.values()
    w.data.joint("drawer_slide").qpos[0] = 0.
    for _ in range(task.required):
        mujoco.mj_step(w.model, w.data)
        result = task.step()
    assert result.success and result.reward == cfg.workbench.reward.complete


def test_open_drawer_is_not_a_free_bonus(cfg):
    w = generate(3, cfg, "arrange")
    goal = Goal("inside", "sponge", "drawer")
    assert "open" not in Monitor(w, goal, cfg).rewards
    hidden = generate(2, cfg, "search")
    assert "open" in Monitor(hidden, goal, cfg).rewards
    assert goal.encode() == next(g.encode() for g in hidden.goals if g == goal)


@pytest.mark.parametrize("clearance", [.001, -.0001])
def test_drawer_accepts_released_sponge_near_front_wall(cfg, clearance):
    """The drawer front has 3 mm more clearance than its back (search seed 31)."""
    w = generate(31, cfg, "search")
    m, d = w.model, w.data
    task = Monitor(w, Goal("inside", "sponge", "drawer"), cfg)
    d.joint("drawer_slide").qpos[0] = cfg.lift.drawer.travel_m
    mujoco.mj_forward(m, d)
    tray = w.supports["drawer"].center(m, d)
    pinch_above(w, tray+[0., 0., .12])
    mujoco.mj_step(m, d)
    assert "carry" in task.step().earned
    half = m.geom("cube_geom").size
    front = d.geom("drawer_front").xpos[0]+m.geom("drawer_front").size[0]
    # While rotating above the rim a corner briefly crosses the front edge.
    sponge = d.joint("cube_joint")
    sponge.qpos[:] = [front+half[0]-.004, tray[1], .105, 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_step(m, d)
    assert not task.step().earned
    # A resting sponge may make soft contact with the vertical front panel.
    sponge.qpos[:] = [front+half[0]+clearance, tray[1], tray[2]+half[2]-.00005, 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_step(m, d)
    if clearance < 0:
        wall = {m.geom("cube_geom").id, m.geom("drawer_front").id}
        assert any(set(c.geom) == wall for c in d.contact)
    assert task.step().earned == ("release",)
    for _ in range(task.required+20):
        mujoco.mj_step(m, d)
        result = task.step()
    assert result.success


@pytest.mark.parametrize("seed", [31, 26, 2, 6])
def test_search_can_lower_open_jaws_into_both_trays(cfg, seed):
    """Sample a straight descent with the jaws across the object's narrow axis."""
    w = generate(seed, cfg, "search")
    assert set(w.sources.values()) == {"teal_tray", "orange_tray"}
    m, d = w.model, w.data
    joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    objects = {g for name in w.sources for g in object_geoms(m, name)}

    def residual(q):
        d.qpos[joints] = [*q, .50]
        mujoco.mj_kinematics(m, d)
        rot = d.body("gripper").xmat.reshape(3, 3)
        return np.r_[d.site("gripperframe").xpos-target, .02*rot[:2, 2], .04*(short @ rot[:, 1])]

    for name in w.sources:
        root = m.geom_bodyid[w.geom(name)]
        target = d.xpos[root].copy()
        short = d.xmat[root].reshape(3, 3)[:, 1].copy()
        x, y = target[:2]-d.joint("shoulder_pan").xanchor[:2]
        q = np.array(cfg.lift.arm_high[:5])
        q[0] = -np.arctan2(y, x)
        q[4] = (np.arctan2(short[1], short[0])+q[0]+np.pi/2) % np.pi - np.pi/2
        for z in np.linspace(.075, target[2], 10):
            target[2] = z
            q = least_squares(residual, q, bounds=m.actuator_ctrlrange[:5].T).x
            assert np.linalg.norm(residual(q)[:3]) < .001
            mujoco.mj_forward(m, d)
            assert all(objects.intersection(c.geom) for c in d.contact)
