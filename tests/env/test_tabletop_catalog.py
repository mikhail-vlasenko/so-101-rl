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
from src.sim.env import CONSTRAINT_ROWS
from src.sim.geometry import opposed_grip
from src.sim.scene import lift_scene
from src.workbench.layouts import candidates
from src.workbench.loaded import LoadedBank
from src.workbench.reachability import Replay
from src.workbench.world import OBJECTS, _geom_name


STACKS = (("sponge", "brick", "eraser"), ("block", "cards", "staples"))


def catalog():
    cfg = config(["recipe=tabletop"])
    m = lift_scene(cfg.lift).compile()
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    return cfg, m


def pickup(m, name):
    desk = next(d for d in candidates(m, TABLETOP) if d.active[TABLETOP.index(name)])
    r = Replay(m, desk, TABLETOP, opened=True, high=True)
    r.pick(name, hold=150)
    return r


def test_catalog_boxes():
    _, m = catalog()
    assert TABLETOP == ("sponge", *OBJECTS)
    for name in OBJECTS:
        body = m.body(name)
        geom = m.geom(name)
        assert body.geomnum[0] == 1 and geom.type[0] == mj.mjtGeom.mjGEOM_BOX
        assert geom.condim[0] == 6
        np.testing.assert_allclose(geom.solref, [.01, 1.])
        assert .018 <= 2*geom.size[1] <= .045
        assert .008 <= body.mass[0] <= .040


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


def test_catalog_grip_loads():
    _, m = catalog()
    with wp.ScopedDevice("cpu"):
        model = mjw.put_model(m)
        for name in TABLETOP:
            r = pickup(m, name)
            d = r.data
            geom = m.geom(_geom_name(name)).id
            jaw = np.full(m.ngeom, -1, np.int32)
            jaw[list(r.loose)] = LOOSE_OBJECT
            jaw[list(r.fixed)] = 0
            jaw[list(r.jaws-r.fixed)] = 1
            data = mjw.put_data(m, d, nconmax=48, njmax=CONSTRAINT_ROWS)
            # Compare forces at the same state, before either integrator advances.
            mj.mj_forward(m, d)
            assert opposed_grip(m, d, geom, r.jaws, r.fixed)
            expected = np.zeros((2, 6))
            wrench = np.zeros(6)
            for i, c in enumerate(d.contact):
                if geom not in c.geom:
                    continue
                side = jaw[c.geom2 if geom == c.geom1 else c.geom1]
                if side < 0:
                    continue
                mj.mj_contactForce(m, d, i, wrench)
                normal = c.frame[:3] if geom == c.geom1 else -c.frame[:3]
                local = normal @ d.geom(geom).xmat.reshape(3, 3)
                axis = np.argmax(abs(local))
                expected[side, 2*axis + int(local[axis] > 0)] += abs(wrench[0])
            c = data.contact
            loads = wp.zeros((1, 2, 6))
            args = [data.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address,
                    data.efc.force, data.geom_xquat, wp.array(jaw, dtype=int),
                    wp.full(1, geom, dtype=int), r.floor, wp.zeros(1, dtype=int), loads, None]
            site = m.site("gripperframe").id
            # Continue under gravity with the final control held fixed.
            for tick in range(150):
                mjw.step(model, data)
                loads.zero_()
                wp.launch(contacts, data.naconmax, inputs=args)
                pos = data.geom_xpos.numpy()[0, geom]
                delta = pos - data.site_xpos.numpy()[0, site]
                assert pos[2] > .10 and grasped(wp.to_torch(loads), torch.tensor([delta @ delta])).item()
                if tick == 0:
                    print(name, "jaw loads (N)", expected.max(1), loads.numpy()[0].max(1))
                    np.testing.assert_allclose(loads.numpy()[0], expected, atol=.01, rtol=.005)


def settle_stack(m, names):
    r = Replay(m, next(candidates(m, TABLETOP)), TABLETOP, opened=True)
    d = r.data
    for i, name in enumerate(TABLETOP):
        geom = m.geom(_geom_name(name))
        d.joint(m.body_jntadr[geom.bodyid[0]]).qpos[:] = [2+i, -1, geom.size[2], 1, 0, 0, 0]
    z = 0.
    joints = []
    for name in names:
        geom = m.geom(_geom_name(name))
        half = geom.size[2]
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
    mj.mj_forward(m, d)
    return d


@pytest.mark.parametrize("names", STACKS)
def test_warp_stack(names):
    _, m = catalog()
    assert m.opt.iterations == 10
    with wp.ScopedDevice("cpu"):
        settle_stack(m, names)
