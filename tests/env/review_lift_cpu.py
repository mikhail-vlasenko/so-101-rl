"""Replay a fixed subset of the held-out policy's servo setpoints on CPU."""
from pathlib import Path
import os

from hydra import compose, initialize
import mujoco
import numpy as np
from omegaconf import OmegaConf
import pytest

from src.table import LAYERS, resize_sponge, lift_scene
from src.base_env import GRASP_MAX_DISTANCE_M
from src.bps_lift_env import SO101LiftEnv
from src.bps_train import runtime_cfg_from_hydra
from sysid.fitted_drive import ARM_FIT, load_drive


def test_offline_checker_pitch():
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "lift.checker.enabled=true"])
    spec = lift_scene(cfg.lift)
    spec.worldbody.add_camera(name="down", pos=[1, 1, 8*cfg.lift.checker.square_m], fovy=90)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=320, width=320) as renderer:
        renderer.update_scene(data, camera="down")
        level = renderer.render().mean(2)
    white = level > (level.min()+level.max())/2
    for axis in (0, 1):
        assert np.median(np.diff(white, axis=axis).sum(axis)) == 15


def _replay_env(cfg, w, tmp_path):
    spec = lift_scene(w)
    spec.meshdir = str(Path("so101/assets").resolve())
    xml = tmp_path/"replay.xml"
    xml.write_text(spec.to_xml())
    env = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg), xml_path=str(xml))
    # Replay consumes the recorded, already profiled setpoints directly.
    load_drive(env.model, ARM_FIT)
    return env


def test_payload_and_layers(tmp_path):
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "dr=none", "shaping=none"])
    w = cfg.lift
    mass = w.mount.bracket_kg + w.mount.board_kg + w.mount.lens_kg
    env = _replay_env(cfg, w, tmp_path)
    m = env.model
    bare = mujoco.MjModel.from_xml_path("so101/scene_lift.xml")
    assert m.nq == bare.nq and m.nv == bare.nv
    assert m.body("wrist_payload").mass[0] == pytest.approx(mass)
    assert m.body_mass.sum() - bare.body_mass.sum() == pytest.approx(mass)
    assert m.body("gripper").mass[0] == bare.body("gripper").mass[0]
    np.testing.assert_allclose(m.body("cube").inertia, bare.body("cube").inertia, rtol=1e-5)
    assert (m.body("wrist_payload").inertia > 0).all()
    np.testing.assert_allclose(m.camera("wrist").pos, w.mount.camera_pos)
    half = np.array([.032, .018, .013])
    resize_sponge(m, w, half)
    foam, scrub = [m.geom(name) for name in LAYERS]
    assert foam.pos[2]+foam.size[2] == pytest.approx(scrub.pos[2]-scrub.size[2])
    assert foam.pos[2]-foam.size[2] == pytest.approx(-half[2])
    assert scrub.pos[2]+scrub.size[2] == pytest.approx(half[2])
    assert scrub.size[2] == pytest.approx(half[2]*w.mount.scrub_fraction)
    assert not foam.contype[0] and not scrub.contype[0]
    env.close()


def test_replay(tmp_path):
    out = Path(os.environ["WRIST_RUN"])
    path = out / "replay.npz"
    if not path.exists():
        pytest.skip("Run src.eval first")
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "dr=none", "shaping=none"])
    folder = out if (out/"config.yaml").exists() else out.parent
    w = OmegaConf.load(folder/"config.yaml")
    env = _replay_env(cfg, w, tmp_path)
    m, d = env.model, env.data
    hold = w.hold_ticks * cfg.lift_env.n_substeps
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
            resize_sponge(m, w, half[i])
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
