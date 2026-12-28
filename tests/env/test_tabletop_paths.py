"""Continuous fitted-drive paths, including both far-sponge chains and Warp contacts."""
import mujoco as mj
import numpy as np
import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")
import warp as wp

from src.policy.instruction import SUBJECTS
from src.policy.settings import config
from src.sim.contacts import contacts, grasped, LOOSE_OBJECT
from src.sim.geometry import FIXED_JAW_NAMES, MOVING_JAW_NAMES, opposed_grip
from src.sim.scene import lift_scene
from src.workbench.chains import CHAINS
from src.workbench.interactions import detent, TRAVEL
from src.workbench.layouts import Layout
from src.workbench.reachability import Replay, Unreachable


def scene(travel=.05):
    w = config(["recipe=interactions_dense", f"lift.drawer.travel_m={travel}"]).lift
    m = lift_scene(w).compile()
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    return m


def layout(swap, dx=0., y=0., yaw=0.):
    angle = (np.pi/2+yaw)/2
    return Layout(tuple((.170+.096*(swap ^ i)+dx, y, z, np.cos(angle), 0., 0., np.sin(angle))
                        for i, z in enumerate((.0125, .014))), ())


@pytest.mark.parametrize("swap", [0, 1])
def test_original_atomic_and_chain_paths(swap):
    m = scene()
    desk = layout(swap)
    for name in SUBJECTS:
        for side in (0, 1):
            Replay(m, desk, SUBJECTS, opened=True, high=True).place(name, side, hold=150)
    for name in ("switch", "drawer"):
        r = Replay(m, desk, SUBJECTS)
        r.fixture(name, True)
        r.fixture(name, False)
    for chain in CHAINS.values():
        r = Replay(m, desk, SUBJECTS)
        for g in chain:
            if g.destination:
                r.place(g.subject, int(g.destination == "right"))
            else:
                r.fixture(g.subject, True)
        assert r.steps <= 3000


def test_long_drawer_hits_tray_before_end_of_travel():
    with pytest.raises(Unreachable, match="teal_tray"):
        Replay(scene(.125), layout(0), SUBJECTS, opened=True)


def test_warp_cpu_detent_and_resisted_drawer():
    with wp.ScopedDevice("cpu"):
        m = scene()
        model = mjw.put_model(m)
        for height in (.01, .04):
            r = Replay(m, layout(1), SUBJECTS)
            d = r.data
            drawer = d.joint("drawer_slide")
            drawer.qpos[0], drawer.qvel[0] = .018, .1
            r.toggle.qpos[0] = height
            pos = int(m.joint("toggle_slide").qposadr[0])
            dof = int(m.joint("toggle_slide").dofadr[0])
            data = mjw.put_data(m, d, nconmax=48, njmax=768)
            for _ in range(40):
                h = r.toggle.qpos[0]
                r.toggle.qfrc_applied[0] = r.weight + 18*((TRAVEL if h > TRAVEL/2 else 0.)-h)
                mj.mj_step(m, d)
                wp.launch(detent, 1, inputs=[data.qpos, data.qfrc_applied, pos, dof, r.weight])
                mjw.step(model, data)
            assert .018 < drawer.qpos[0] < .04 and abs(drawer.qvel[0]) < .01
            assert (r.toggle.qpos[0] > TRAVEL/2) == (height > TRAVEL/2)
            np.testing.assert_allclose(data.qpos.numpy()[0, -2:], d.qpos[-2:], atol=.0001)


def test_matched_cpu_warp_jaw_loads():
    with wp.ScopedDevice("cpu"):
        m = scene()
        model = mjw.put_model(m)
        jaw = np.full(m.ngeom, -1, np.int32)
        for side, names in enumerate((FIXED_JAW_NAMES, MOVING_JAW_NAMES)):
            for name in names:
                jaw[m.geom(name).id] = side
        for name in SUBJECTS:
            r = Replay(m, layout(int(name == "sponge")), SUBJECTS)
            jaw[list(r.loose)] = LOOSE_OBJECT
            geom = m.geom("cube_geom" if name == "sponge" else name).id
            r.pick(name)
            d = r.data
            assert opposed_grip(m, d, geom, r.jaws, r.fixed)
            data = mjw.put_data(m, d, nconmax=48, njmax=768)
            mjw.step(model, data)
            c = data.contact
            flags = wp.zeros(1, dtype=int)
            loads = wp.zeros((1, 2, 6))
            wp.launch(contacts, data.naconmax, inputs=[
                data.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address,
                data.efc.force, data.geom_xquat, wp.array(jaw, dtype=int),
                wp.full(1, geom, dtype=int), r.floor, flags, loads, None])
            dist = d.geom(geom).xpos-d.site("gripperframe").xpos
            assert grasped(wp.to_torch(loads), torch.tensor([dist @ dist])).item()


def test_open_drawer_camera_clearance_at_far_slot_extremes():
    w = config(["recipe=interactions_dense"]).lift
    m = scene()
    c = w.sort
    # The old negative-yaw limit put the camera into the drawer front.
    with pytest.raises(Unreachable, match="camera_contact"):
        Replay(m, layout(1, .008, .015, -.45), SUBJECTS, opened=True).pick("sponge")
    for yaw in (-c.yaw_jitter, c.yaw_jitter):
        for swap, name in enumerate(("brick", "sponge")):
            desk = layout(swap, c.object_x-.218+c.xy_jitter[0], c.xy_jitter[1], yaw)
            Replay(m, desk, SUBJECTS, opened=True).pick(name, hold=150)


def test_only_fingers_can_claim_fixture_contacts():
    from src.sim.contacts import OUTER_JAW, PADDLE, PULL_BAR
    from src.sim.geometry import FOREIGN_CONTACT, HANDLE_CONTACT, SWITCH_CONTACT
    with wp.ScopedDevice("cpu"):
        # Each world has one colliding pair. The wrist mount, a loose prop
        # and a proximal link cannot masquerade as a hooked handle.
        tags = wp.array([-1, 0, OUTER_JAW, PULL_BAR, PADDLE, LOOSE_OBJECT], dtype=int)
        pairs = wp.array([[0, 3], [4, 0], [5, 3], [3, 2], [1, 4]], dtype=wp.vec2i)
        n = len(pairs)
        flags = wp.zeros(n, dtype=int)
        wp.launch(contacts, n, inputs=[
            wp.array([n], dtype=int), wp.array(np.arange(n), dtype=int), pairs,
            wp.zeros(n, dtype=wp.mat33), wp.zeros(n), wp.zeros((n, 1), dtype=int),
            wp.zeros((n, 1)), wp.zeros((n, 6), dtype=wp.quat), tags,
            wp.full(n, 5, dtype=int), -1, flags, wp.zeros((n, 2, 6)), None])
        assert flags.numpy().tolist() == [0, 0, FOREIGN_CONTACT, HANDLE_CONTACT, SWITCH_CONTACT]
