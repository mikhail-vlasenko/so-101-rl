"""CPU replay contact and table motion diagnostics."""
import numpy as np
import mujoco
import pytest

from src.sim.geometry import _cube_faces_opposed, _dominant_loaded_cube_face
from src.observations.cpu_env import RuntimeEnvConfig, SO101LiftEnv


@pytest.mark.parametrize("landing", [False, True])
def test_slide_distance_only_counts_supported_substeps(cpu_lift_cfg, monkeypatch, landing):
    env = SO101LiftEnv(env_cfg=cpu_lift_cfg, cfg=RuntimeEnvConfig())
    env.reset(seed=0)
    start = np.array([0.2, 0.0, 0.05])
    env._motion_prev_cube_xy = start[:2].copy()
    end = start.copy()
    # Lift-off / landing halfway through one control tick. Airborne travel is
    # deliberately faster, and must not leak into the next supported substep.
    for i in range(env.n_substeps):
        supported = (i >= env.n_substeps // 2) == landing
        monkeypatch.setattr(env, "_cube_has_table_contact", lambda value=supported: value)
        end[0] += (0.03 if supported else 0.3) * env.model.opt.timestep
        env.data.qpos[env.cube_qpos_idx:env.cube_qpos_idx + 3] = end
        env._record_table_motion()
    assert env._table_slide_distance == pytest.approx(0.03 * env._step_dt / 2)
    env.reset(seed=1)
    assert env._table_slide_distance == 0.0
    env.close()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_table_contact_detection_uses_actual_rotated_geometry(cpu_lift_cfg, axis):
    env = SO101LiftEnv(env_cfg=cpu_lift_cfg, cfg=RuntimeEnvConfig())
    try:
        env.reset(seed=0)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        if axis == 0:
            quat = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
        elif axis == 1:
            quat = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])
        idx = env.cube_qpos_idx
        env.data.qpos[idx:idx + 3] = [0.25, 0.0, env.cube_half_extents[axis] - 0.0001]
        env.data.qpos[idx + 3:idx + 7] = quat
        mujoco.mj_forward(env.model, env.data)
        assert env._cube_has_table_contact()
        # Even a 1mm gap is free; the old near-table height proxy would include it.
        env.data.qpos[idx + 2] += 0.0011
        mujoco.mj_forward(env.model, env.data)
        assert not env._cube_has_table_contact()
    finally:
        env.close()


@pytest.mark.parametrize("airborne", [False, True])
def test_physics_substeps_report_table_motion_and_episode_totals(cpu_lift_cfg, airborne):
    env = SO101LiftEnv(env_cfg=cpu_lift_cfg, cfg=RuntimeEnvConfig())
    try:
        env.reset(seed=0, options={
            "cube_pos": np.array([0.25, 0.0, 0.15 if airborne else
                                  env.model.geom_size[env.cube_geom_id, 2] - 0.0001]),
            "cube_quat": np.array([1.0, 0.0, 0.0, 0.0])})
        env.data.qvel[env.cube_dofadr] = 0.2
        mujoco.mj_forward(env.model, env.data)
        env.step_count = env.max_steps - 1
        _, _, _, truncated, info = env.step(np.zeros(6, dtype=np.float32))
        assert truncated
        if airborne:
            assert info["table_slide_distance_m"] == 0.0
        else:
            assert info["table_slide_distance_m"] > 0.0
        assert info["episode_table_slide_distance_m"] == info["table_slide_distance_m"]
    finally:
        env.close()


def test_loaded_contact_faces_are_classified_in_cube_frame():
    """Jaw contact quality follows the sponge faces, including under rotation."""
    angle = np.pi / 3.0
    cube_rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    world_pos_x = cube_rotation @ np.array([1.0, 0.0, 0.0])
    world_neg_x = cube_rotation @ np.array([-1.0, 0.0, 0.0])
    world_pos_y = cube_rotation @ np.array([0.0, 1.0, 0.0])

    pos_x_face = _dominant_loaded_cube_face(
        cube_rotation, [world_pos_x, world_pos_y], [4.0, 1.0])
    neg_x_face = _dominant_loaded_cube_face(
        cube_rotation, [world_neg_x], [3.0])
    pos_y_face = _dominant_loaded_cube_face(
        cube_rotation, [world_pos_y], [3.0])

    assert pos_x_face == (0, 1)
    assert neg_x_face == (0, -1)
    assert _cube_faces_opposed(pos_x_face, neg_x_face)
    assert not _cube_faces_opposed(pos_x_face, pos_y_face)
    assert not _cube_faces_opposed(pos_x_face, pos_x_face)


def test_detect_grasp_rejects_adjacent_face_corner_pinch(cpu_lift_cfg, monkeypatch):
    env = SO101LiftEnv(env_cfg=cpu_lift_cfg, cfg=RuntimeEnvConfig())
    env.reset(seed=0)
    cube_pos = env._get_cube_pos().copy()
    monkeypatch.setattr(env, "_get_ee_pos", lambda: cube_pos.copy())

    monkeypatch.setattr(env, "_has_opposed_gripper_contact", lambda: False)
    assert not env._detect_grasp()
    monkeypatch.setattr(env, "_has_opposed_gripper_contact", lambda: True)
    assert env._detect_grasp()
