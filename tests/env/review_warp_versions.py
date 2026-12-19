"""Opt-in CPU controls for the Warp contact investigation.

Run under mujoco_env first, then with the 4.2 overlay. Retain the same
servo-profile setpoints, starts and timestep in both processes.
"""
from pathlib import Path

import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest


OUT = Path("outputs/warp_bench")


def replay(model, initial, controls):
    with Rollout(nthread=8) as pool:
        states, _ = pool.rollout(model, [mujoco.MjData(model) for _ in range(8)],
                                 initial, controls)
    assert np.isfinite(states).all()
    assert (np.diff(states[:, :, 0], axis=1) > 0).all()
    return states[:, :, 1:1+model.nq].copy()


def describe(label, reference, observed, joints, cube, pickups):
    errors = abs(observed[:, :, joints] - reference[:, :, joints])
    final = errors[:, -1]
    peak = np.unravel_index(final.argmax(), final.shape)
    displacement = np.linalg.norm(observed[:, -1, cube:cube+3] -
                                  reference[:, -1, cube:cube+3], axis=1)
    print(label, "max final rad", final.max(), "row and motor", tuple(map(int, peak)),
          "rows above 0.01", np.flatnonzero(final.max(axis=1) > 0.01),
          "max across time", errors.max(), "peak final sponge mm", 1000*displacement.max(),
          "pickup final z mm", 1000*observed[pickups, -1, cube+2])


def test_cpu_versions():
    if not (OUT / "contact.npz").exists():
        pytest.skip("Generate contact.npz with review_warp_cpu.py first")
    with np.load(OUT / "contact.npz") as f:
        t = dict(f)
    model = mujoco.MjModel.from_xml_path(str(t["xml"]))
    n = len(t["q"])
    initial = np.column_stack((np.zeros(n), t["q"], np.zeros((n, model.nv)), t["act"]))
    ctrl = t["ctrl"]
    q = replay(model, initial, ctrl)
    joints = t["joints"]
    cube = int(model.joint("cube_joint").qposadr[0])
    path = OUT / "cpu35_contact.npz"
    print("CPU", mujoco.__version__)
    if mujoco.__version__ == "3.5.0":
        np.testing.assert_array_equal(q[:, -1], t["final"])
        np.savez(path, q=q, initial=initial, ctrl=ctrl)
    else:
        assert mujoco.__version__ == "4.2.0"
        if not path.exists():
            pytest.skip("Generate cpu35_contact.npz in the original mujoco_env first")
        with np.load(path) as old:
            np.testing.assert_array_equal(initial, old["initial"])
            np.testing.assert_array_equal(ctrl, old["ctrl"])
            np.testing.assert_array_equal(old["q"][:, -1], t["final"])
            describe("3.5 vs 4.2", old["q"], q, joints, cube, t["pickups"])

    # Isolate representability of inputs from precision of the integration.
    rounded = replay(model, initial.astype(np.float32).astype(float),
                     ctrl.astype(np.float32).astype(float))
    describe("round only inputs", q, rounded, joints, cube, t["pickups"])

    if mujoco.__version__ == "3.5.0":
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
    else:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    flipped = replay(model, initial, ctrl)
    describe("flip multiccd", q, flipped, joints, cube, t["pickups"])
    if mujoco.__version__ == "4.2.0":
        with np.load(path) as old:
            describe("3.5 vs 4.2 multiccd off", old["q"], flipped, joints, cube, t["pickups"])


def test_local_version_error():
    """Take isolated steps from the CPU 4.2 states used in the GPU comparison."""
    if not (OUT / "parity.npz").exists():
        pytest.skip("Generate parity.npz with review_warp_parity.py first")
    with np.load(OUT / "contact.npz") as f, np.load(OUT / "parity.npz") as data:
        t = dict(f)
        q, v, act = data["cpu"], data["v"], data["act"]
        counts = data["counts"]
        warm = data["warm"]
    model = mujoco.MjModel.from_xml_path(str(t["xml"]))
    worlds, steps, _ = t["ctrl"].shape
    assert q.shape == (worlds, steps+1, model.nq)
    cube = int(model.joint("cube_joint").qposadr[0])
    joints = t["joints"]
    times = np.broadcast_to(np.arange(steps)*model.opt.timestep, (worlds, steps))
    state = np.concatenate((times[:, :, None], q[:, :-1], v, act), axis=-1)
    ctrl = t["ctrl"].reshape(-1, 1, model.nu)
    for multi in (False, True):
        if mujoco.__version__ == "3.5.0":
            model.opt.enableflags = int(mujoco.mjtEnableBit.mjENBL_MULTICCD) if multi else 0
        else:
            model.opt.disableflags = 0 if multi else int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        with Rollout(nthread=8) as pool:
            result, _ = pool.rollout(model, [mujoco.MjData(model) for _ in range(8)],
                                     state.reshape(worlds*steps, -1), ctrl,
                                     initial_warmstart=warm.reshape(-1, model.nv))
        error = result[:, 0, 1:1+model.nq].reshape(worlds, steps, model.nq) - q[:, 1:]
        arm = abs(error[:, :, joints]).max(axis=2)
        mm = 1000*np.linalg.norm(error[:, :, cube:cube+3], axis=2)
        if mujoco.__version__ == "4.2.0" and multi:
            assert np.max(abs(error)) < 1e-10
        mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
        print("multiccd", multi, "max arm", arm.max(), "max mm", mm.max())
        for label, mask in (("mesh", counts[:, :, mesh].any(axis=2)),
                            ("other contact", counts.any(axis=2) & ~counts[:, :, mesh].any(axis=2)),
                            ("no arm-sponge contact", ~counts.any(axis=2))):
            print(label, "n", mask.sum(), "mm >0.1", (mm[mask] > 0.1).sum(),
                  "mm >1", (mm[mask] > 1).sum(), "mrad >1", (arm[mask] > 0.001).sum())
        if not multi:
            row, step = np.unravel_index(mm.argmax(), mm.shape)
            print("peak single-contact error", row, step,
                  "reference contact geoms", counts[row, step].nonzero()[0])
