"""Physical checks for the six-object catalog with the training contact budget."""
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")
import warp as wp

from src.control.servo_target import ServoTargetLimiter
from src.policy.instruction import TABLETOP
from src.policy.settings import config
from src.sim.contacts import contacts, grasped, LOOSE_OBJECT
from src.sim.env import CONSTRAINT_ROWS, _snapshot
from src.sim.geometry import HEX_AXES, opposed_grip
from src.sim.scene import lift_scene
from src.workbench.layouts import candidates
from src.workbench.loaded import LoadedBank
from src.workbench.reachability import Replay
from src.workbench.world import OBJECTS, _geom_name, contact_frames, half_size, object_geoms


STACKS = (("sponge", "brick", "eraser"), ("carton", "charger", "pad"))


def catalog(*, crushable_carton=True):
    cfg = config(["recipe=tabletop", f"lift.sort.crushable_carton={str(crushable_carton).lower()}"])
    m = lift_scene(cfg.lift).compile()
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    return cfg, m


def pickup(m, name):
    desk = next(d for d in candidates(m, TABLETOP) if d.active[TABLETOP.index(name)])
    r = Replay(m, desk, TABLETOP, opened=True, high=True)
    r.pick(name, hold=150)
    return r


def test_catalog_shapes():
    _, m = catalog()
    assert TABLETOP == ("sponge", *OBJECTS)
    for name in OBJECTS:
        ids = list(object_geoms(m, name))
        assert (m.geom_condim[ids] == 6).all()
        np.testing.assert_allclose(m.geom_solref[ids], [[.01, 1.]]*len(ids))
        assert .018 <= 2*half_size(m, name)[1] <= .045
        assert .008 <= m.body_subtreemass[m.body(name).id] <= .040
    for name in ("charger", "eraser", "pad"):
        assert m.geom(name).type[0] == mj.mjtGeom.mjGEOM_MESH
    assert len(object_geoms(m, "charger")) == 3
    assert m.jnt_springyield[m.joint("carton_crush").id] > 0


def test_hexagon_distinguishes_oblique_faces():
    """Two slanted normals with opposite X signs need not be opposed."""
    from src.sim.geometry import _cube_faces_opposed, _dominant_loaded_cube_face

    def face(n):
        return _dominant_loaded_cube_face(np.eye(3), [n], [1.], hexagonal=True)

    for n in HEX_AXES:
        assert _cube_faces_opposed(face(n), face(-n))
    assert not _cube_faces_opposed(face(HEX_AXES[0]), face(-HEX_AXES[3]))


def test_catalog_loaded_starts():
    cfg, m = catalog()
    ids = [m.geom(_geom_name(n)).id for n in TABLETOP]
    env = SimpleNamespace(model=m, q=torch.zeros(1), w=cfg.lift, ee_id=m.site("gripperframe").id,
                          drive=SimpleNamespace(limiter=ServoTargetLimiter(m, cfg.lift_env.action_scale)))
    task = SimpleNamespace(c=cfg.lift.machine, origin=torch.tensor([cfg.lift.sort.object_x, 0.]),
                           pair=SimpleNamespace(names=TABLETOP, ids=ids))
    gravity = m.opt.gravity.copy()
    bank = LoadedBank(env, task, np.random.default_rng(42))
    assert bank.obj_pose.shape == (len(TABLETOP), 32, 7)
    assert torch.isfinite(bank.obj_pose).all()
    assert (bank.obj_pose[:, :, 2] > task.c.base_height + task.c.rim).all()
    np.testing.assert_array_equal(m.opt.gravity, gravity)
    assert torch.isfinite(bank.compression).all()
    compression, dent = bank.compression.T
    assert (dent > 0).any() and (dent >= 0).all()
    assert (compression >= dent).all() and (compression <= m.joint("carton_crush").range[1]).all()


def cpu_loads(r, geom, jaw):
    m, d = r.model, r.data
    expected = np.zeros((2, 8))
    parts = r.parts[geom]
    body = m.geom_bodyid[geom]
    wrench = np.zeros(6)
    for i, c in enumerate(d.contact):
        if not r.loose_target(geom, c):
            continue
        side = jaw[c.geom2 if c.geom1 in parts else c.geom1]
        if side < 0:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        normal = c.frame[:3] if c.geom1 in parts else -c.frame[:3]
        local = normal @ d.xmat[body].reshape(3, 3)
        if m.body(body).name == "pad":
            local = HEX_AXES @ local
        axis = np.argmax(abs(local))
        expected[side, 2*axis + int(local[axis] > 0)] += abs(wrench[0])
    return expected


def test_catalog_grip_loads():
    _, m = catalog()
    with wp.ScopedDevice("cpu"):
        model = mjw.put_model(m)
        frames = wp.array(contact_frames(m, TABLETOP), dtype=wp.vec3i)
        for name in TABLETOP:
            r = pickup(m, name)
            d = r.data
            geom = m.geom(_geom_name(name)).id
            jaw = np.full(m.ngeom, -1, np.int32)
            jaw[list(r.loose)] = LOOSE_OBJECT
            jaw[list(r.fixed)] = 0
            jaw[list(r.jaws-r.fixed)] = 1
            data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
            mesh = m.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH
            c = data.contact
            loads = wp.zeros((1, 2, 8))
            target = wp.full(1, geom, dtype=int)
            args = [data.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address,
                    data.efc.force, data.xquat, wp.array(jaw, dtype=int),
                    target, r.floor, wp.zeros(1, dtype=int), loads, None, frames, None]
            site = m.site("gripperframe").id
            # Continue under gravity with the final control held fixed.
            poses = wp.zeros((1, 2))
            for tick in range(150):
                mj.mj_step(m, d)
                mjw.step(model, data)
                loads.zero_()
                wp.launch(contacts, data.naconmax, inputs=args)
                wp.launch(_snapshot, 1, inputs=[data.xpos, data.site_xpos, target, site, poses, frames])
                dist2, height = wp.to_torch(poses).unbind(1)
                assert height.item() > .10 and grasped(wp.to_torch(loads), dist2).item()
                assert opposed_grip(m, d, geom, r.jaws, r.fixed)
                if tick in (0, 149):
                    expected = cpu_loads(r, geom, jaw)
                    actual = loads.numpy()[0]
                    print(name, tick, "jaw loads (N)", expected.max(1), actual.max(1))
                    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
                    # Convex mesh solvers can pick different contact points.
                    # Compare at transfer and again after independent integration.
                    tolerance = .005
                    if mesh:
                        tolerance = .10 if tick == 0 else .05
                    np.testing.assert_allclose(actual, expected, atol=.01, rtol=tolerance)


def test_carton_yields_then_resets():
    _, m = catalog()
    d = pickup(m, "carton").data
    slide = m.joint("carton_crush")
    pos = slide.qposadr[0]
    plastic = m.jnt_plasticadr[slide.id]
    assert 0 < d.plastic[plastic] < d.qpos[pos]
    with wp.ScopedDevice("cpu"):
        model = mjw.put_model(m)
        data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
        d.ctrl[-1] = .72
        wp.to_torch(data.ctrl)[:, -1] = .72
        for _ in range(20):
            mj.mj_step(m, d)
            mjw.step(model, data)
        dent = data.plastic.numpy()[0, plastic]
        print("permanent dent (mm)", 1000*dent)
        assert dent > .001
        assert d.plastic[plastic] == pytest.approx(dent, abs=.0001)
        assert data.qpos.numpy()[0, pos] == pytest.approx(dent, abs=.0001)
        mjw.reset_data(model, data)
        assert data.qpos.numpy()[0, pos] == data.plastic.numpy()[0, plastic] == 0.


def test_carton_full_close_stays_within_half_shell():
    """A hard close must not push a panel through the opposite jaw."""
    _, m = catalog()
    d = pickup(m, "carton").data
    d.ctrl[-1] = m.actuator_ctrlrange[-1, 0]
    slide = m.joint("carton_crush")
    pos = slide.qposadr[0]
    with wp.ScopedDevice("cpu"):
        model = mjw.put_model(m)
        data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
        peak = 0.
        for _ in range(150):
            mj.mj_step(m, d)
            mjw.step(model, data)
            assert not data.overflow.numpy()[0]
            peak = max(peak, d.qpos[pos], data.qpos.numpy()[0, pos])
        # The limit is soft. Bound the transient overshoot and steady error.
        assert peak < slide.range[1]+.002
        assert data.qpos.numpy()[0, pos] == pytest.approx(slide.range[1], abs=.0002)
        assert d.qpos[pos] == pytest.approx(slide.range[1], abs=.0002)


def settle_stack(m, names):
    r = Replay(m, next(candidates(m, TABLETOP)), TABLETOP, opened=True)
    d = r.data
    for i, name in enumerate(TABLETOP):
        geom = m.geom(_geom_name(name))
        d.joint(m.body_jntadr[geom.bodyid[0]]).qpos[:] = [2+i, -1, half_size(m, name)[2], 1, 0, 0, 0]
    z = 0.
    joints = []
    for name in names:
        geom = m.geom(_geom_name(name))
        half = half_size(m, name)[2]
        joint = m.body_jntadr[geom.bodyid[0]]
        joints.append(joint)
        d.joint(joint).qpos[:] = [.21, 0, z+half, 1, 0, 0, 0]
        z += 2*half
    r.toggle.qfrc_applied[0] = r.weight
    mj.mj_forward(m, d)
    q = m.jnt_qposadr[joints, None] + np.arange(7)
    v = m.jnt_dofadr[joints, None] + np.arange(6)
    initial = d.qpos[q].copy()
    model = mjw.put_model(m)
    data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
    flags = 0
    speeds = []
    trace = []
    for i in range(300):
        mjw.step(model, data)
        flags |= int(data.overflow.numpy()[0])
        if i >= 150:
            speeds.append(abs(data.qvel.numpy()[0, v]))
            trace.append(data.qpos.numpy()[0, q])
    assert not flags, mjw.OverflowType(flags)
    trace = np.array(trace)
    speeds = np.array(speeds)
    drift = abs(trace[:, :, :3] - initial[:, :3]).max()
    print(names, "peak drift (m)", drift, "peak speed (m/s)", speeds[:, :, :3].max())
    assert drift < .002
    assert trace[:, :, 3].min() > .9999
    assert speeds[:, :, :3].max() < .001
    assert speeds[:, :, 3:].max() < .01
    d.qpos[:] = data.qpos.numpy()[0]
    d.plastic[:] = data.plastic.numpy()[0]
    mj.mj_forward(m, d)
    return d


def test_rigid_carton_is_default_and_passes_grasp_loaded_and_stack():
    cfg = config(["recipe=tabletop"])
    assert cfg.lift.sort.crushable_carton is False
    m = lift_scene(cfg.lift).compile()
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    assert mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "carton_crush") == -1
    assert len(object_geoms(m, "carton")) == 1
    assert m.body_subtreemass[m.body("carton").id] == pytest.approx(OBJECTS["carton"][1])
    r = pickup(m, "carton")
    assert opposed_grip(m, r.data, m.geom("carton").id, r.jaws, r.fixed)
    ids = [m.geom(_geom_name(n)).id for n in TABLETOP]
    env = SimpleNamespace(model=m, q=torch.zeros(1), w=cfg.lift, ee_id=m.site("gripperframe").id,
                          drive=SimpleNamespace(limiter=ServoTargetLimiter(m, cfg.lift_env.action_scale)))
    task = SimpleNamespace(c=cfg.lift.machine, origin=torch.tensor([cfg.lift.sort.object_x, 0.]),
                           pair=SimpleNamespace(names=TABLETOP, ids=ids))
    bank = LoadedBank(env, task, np.random.default_rng(42), per_obj=4)
    assert bank.carton is None
    assert bank.obj_pose.shape == (len(TABLETOP), 4, 7)
    with wp.ScopedDevice("cpu"):
        settle_stack(m, ("carton", "charger", "pad"))


@pytest.mark.parametrize("names", STACKS)
def test_warp_stack(names):
    _, m = catalog()
    assert m.opt.iterations == 10
    with wp.ScopedDevice("cpu"):
        settle_stack(m, names)


def test_stack_contacts_recognize_compound_support_target():
    from src.sim.geometry import FOREIGN_CONTACT, SUPPORT_CONTACT, TRAY_CONTACT

    _, m = catalog(crushable_carton=False)
    with wp.ScopedDevice("cpu"):
        d = settle_stack(m, ("carton", "charger", "pad"))
        model = mjw.put_model(m)
        data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
        mjw.step(model, data)
        frames = wp.array(contact_frames(m, TABLETOP), dtype=wp.vec3i)
        jaw = np.full(m.ngeom, -1, np.int32)
        for name in TABLETOP:
            jaw[list(object_geoms(m, name))] = LOOSE_OBJECT
        c = data.contact
        charger = m.geom("charger").id
        carton = m.geom("carton").id
        pad = m.geom("pad").id
        floor = m.geom("floor").id

        def probe(target_id, support_id):
            flags = wp.zeros(1, dtype=int)
            loads = wp.zeros((1, 2, 8))
            wp.launch(contacts, data.naconmax, inputs=[
                data.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address,
                data.efc.force, data.xquat, wp.array(jaw, dtype=int),
                wp.full(1, target_id, dtype=int), floor, flags, loads, None, frames,
                wp.full(1, support_id, dtype=int)])
            return int(flags.numpy()[0])

        # Pad resting on charger: with support=charger it sets SUPPORT|TRAY and no FOREIGN.
        f_stack = probe(pad, charger)
        assert (f_stack & (SUPPORT_CONTACT | TRAY_CONTACT)) == (SUPPORT_CONTACT | TRAY_CONTACT)
        assert not (f_stack & FOREIGN_CONTACT)
        # Without support target (-1), touching charger is a foreign contact.
        f_nonstack = probe(pad, -1)
        assert (f_nonstack & FOREIGN_CONTACT) and not (f_nonstack & TRAY_CONTACT)
        # Sponge resting on the floor with support=charger sets SUPPORT only, NOT TRAY_CONTACT.
        sponge = m.geom("cube_geom").id
        f_floor = probe(sponge, charger)
        assert (f_floor & SUPPORT_CONTACT) and not (f_floor & TRAY_CONTACT) and not (f_floor & FOREIGN_CONTACT)
        # Carton touching floor + charger with support=pad sees SUPPORT|FOREIGN, NOT TRAY_CONTACT.
        f_wrong_obj = probe(carton, pad)
        assert (f_wrong_obj & SUPPORT_CONTACT) and (f_wrong_obj & FOREIGN_CONTACT) and not (f_wrong_obj & TRAY_CONTACT)
