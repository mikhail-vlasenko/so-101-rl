"""Replay a fixed subset of the held-out policy's servo setpoints on CPU."""
from pathlib import Path
import os

from hydra import compose, initialize
import mujoco
import numpy as np
import pytest

from research.wrist_table import wrist_scene
from src.base_env import GRASP_MAX_DISTANCE_M
from src.train import env_specs, runtime_cfg_from_hydra


def test_offline_checker_pitch():
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "wrist.checker.enabled=true"])
    spec = wrist_scene(cfg.wrist)
    spec.worldbody.add_camera(name="down", pos=[1, 1, 8*cfg.wrist.checker.square_m], fovy=90)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=320, width=320) as renderer:
        renderer.update_scene(data, camera="down")
        level = renderer.render().mean(2)
    white = level > (level.min()+level.max())/2
    for axis in (0, 1):
        assert np.median(np.diff(white, axis=axis).sum(axis)) == 15


def test_replay():
    out = Path(os.environ["WRIST_RUN"])
    path = out / "replay.npz"
    if not path.exists():
        pytest.skip("Run research.eval_wrist first")
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "dr=none", "shaping=none"])
    _, env, _ = env_specs(cfg, str(Path.cwd()), runtime_cfg_from_hydra(cfg), cfg.train.n_envs)
    m, d = env.model, env.data
    hold = cfg.wrist.hold_ticks * cfg.lift_env.n_substeps
    with np.load(path) as trace:
        q, ctrl = trace["q"][:128], trace["ctrl"][:, :128]
        half = trace["half"][:len(q)] if "half" in trace else None
        gpu_final = trace["final"][:len(q)]
        gpu_success = trace["success"][:len(q)]
    high = np.zeros((len(q), len(ctrl)), bool)
    floor = np.zeros_like(high)
    final = np.empty_like(q)
    for i, initial in enumerate(q):
        if half is not None:
            env._set_cube_half_extents(half[i])
            m.geom_rbound[env.cube_geom_id] = np.linalg.norm(half[i])
            m.geom_aabb[env.cube_geom_id, 3:] = half[i]
        mujoco.mj_resetData(m, d)
        d.qpos[:] = initial
        d.act[:] = initial[env.joint_qposadr]
        for k, action in enumerate(ctrl[:, i]):
            d.ctrl[:] = action
            mujoco.mj_step(m, d)
            # Kinematics and load data both refer to the pre-integration pose.
            xyz = d.geom_xpos[env.cube_geom_id]
            high[i, k] = (xyz[2] >= cfg.lift_env.target_height
                          and np.linalg.norm(xyz-env._get_ee_pos()) < GRASP_MAX_DISTANCE_M
                          and env._has_opposed_gripper_contact())
            # Include group 4 jaw meshes as in the GPU audit.
            floor[i, k] = any(env.floor_geom_id in contact.geom
                              and env.cube_geom_id not in contact.geom
                              and contact.dist <= 0 for contact in d.contact)
        final[i] = d.qpos
        assert d.time == pytest.approx(len(ctrl)*m.opt.timestep)
    assert np.isfinite(final).all()
    held = np.lib.stride_tricks.sliding_window_view(high, hold, axis=1).all(axis=2)
    won = held.any(axis=1)
    c = env.cube_qpos_idx
    err = 1000*np.linalg.norm(final[:, c:c+3]-gpu_final[:, c:c+3], axis=1)
    print("CPU", mujoco.__version__, "traces", len(q), "GPU holds", gpu_success.sum(),
          "CPU holds", won.sum(), "disagree", (gpu_success != won).sum(),
          "still held", held[:, -1].sum(), "arm-table contact", floor.any(axis=1).sum(),
          "final sponge error mm p50/p95/max", np.percentile(err, [50, 95, 100]))
