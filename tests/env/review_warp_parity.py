"""Isolate Warp integration drift from local collision and solver differences.

Run review_warp_cpu.py first, then use the GPU overlay in research/warp-bench.md.
Each GPU variant changes one option relative to Warp's default. CPU 4.2 is
fixed throughout. X and Y in trace coordinates (X, Y) are zero-based world
and physics substep. Position index Y+1 is the result of substep Y.
"""
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

OUT = Path("outputs/warp_bench")
SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS


@pytest.fixture(scope="module")
def trace():
    if not (OUT / "contact.npz").exists():
        pytest.skip("Generate contact.npz with review_warp_cpu.py first")
    with np.load(OUT / "contact.npz") as file:
        return dict(file)


@pytest.fixture(scope="module")
def reference(trace):
    """Preserve the complete CPU inputs needed to restart any individual step."""
    assert mujoco.__version__ == "4.2.0"
    model = mujoco.MjModel.from_xml_path(str(trace["xml"]))
    worlds, steps, _ = trace["ctrl"].shape
    q = np.empty((worlds, steps + 1, model.nq))
    v = np.empty((worlds, steps, model.nv))
    warm = np.empty_like(v)
    act = np.empty((worlds, steps, model.na))
    counts = np.zeros((worlds, steps, model.ngeom), dtype=np.int16)
    cube = int(trace["cube"])
    for i in range(worlds):
        data = mujoco.MjData(model)
        data.qpos[:] = trace["q"][i]
        data.act[:] = trace["act"][i]
        for k, ctrl in enumerate(trace["ctrl"][i]):
            data.ctrl[:] = ctrl
            q[i, k] = data.qpos
            v[i, k] = data.qvel
            warm[i, k] = data.qacc_warmstart
            act[i, k] = data.act
            mujoco.mj_step(model, data)
            pairs = data.contact.geom
            touching = pairs[(pairs == cube).any(axis=1)]
            counts[i, k] = np.bincount(touching[touching != cube], minlength=model.ngeom)
        q[i, -1] = data.qpos
    counts[:, :, int(trace["floor"])] = 0
    return dict(cpu=q, v=v, warm=warm, act=act, counts=counts)


def gpu_data(model, n):
    return mjw.make_data(model, nworld=n, nconmax=32, njmax=320)


def free_replay(model, m, trace):
    worlds, steps, _ = trace["ctrl"].shape
    d = gpu_data(model, worlds)
    d.qpos.assign(trace["q"])
    d.act.assign(trace["act"])
    ctrl = wp.array(np.ascontiguousarray(trace["ctrl"].transpose(1, 0, 2)), dtype=float)
    q = np.empty((worlds, steps + 1, model.nq))
    q[:, 0] = d.qpos.numpy()
    with wp.ScopedCapture() as graph:
        mjw.step(m, d)
    for k in range(steps):
        wp.copy(d.ctrl, ctrl[k])
        wp.capture_launch(graph.graph)
        q[:, k+1] = d.qpos.numpy()
    assert not (d.overflow.numpy() & ~int(SOLVER_LIMITS)).any()
    assert np.isfinite(q).all()
    return q


def isolated_steps(model, m, trace, ref):
    """Reset each world to the CPU state, including warmstart, before each step."""
    n, steps, _ = trace["ctrl"].shape
    d = gpu_data(model, 1024)
    assert n * steps % d.nworld == 0
    q = np.empty((n * steps, model.nq))
    counts = np.zeros((n * steps, model.ngeom), dtype=np.int16)
    solver = np.zeros((n * steps, 2), dtype=int)
    cube = int(trace["cube"])
    inputs = [(d.qpos, ref["cpu"][:, :-1]), (d.qvel, ref["v"]),
              (d.qacc_warmstart, ref["warm"]), (d.act, ref["act"]), (d.ctrl, trace["ctrl"])]
    flat = [(field, array.reshape(-1, array.shape[2])) for field, array in inputs]
    for i in range(0, n * steps, d.nworld):
        sel = slice(i, i + d.nworld)
        mjw.reset_data(m, d)
        for field, array in flat:
            field.assign(array[sel])
        mjw.step(m, d)
        q[sel] = d.qpos.numpy()
        ncon = d.nacon.numpy()[0]
        ids = d.contact.worldid.numpy()[:ncon]
        pair = d.contact.geom.numpy()[:ncon]
        mask = (pair == cube).any(axis=1)
        other = pair[mask]
        np.add.at(counts, (ids[mask] + i, other[other != cube]), 1)
        solver[sel, 0] = d.solver_niter.numpy()
        solver[sel, 1] = d.overflow.numpy()
    counts[:, int(trace["floor"])] = 0
    assert np.isfinite(q).all()
    assert not (solver[:, 1] & ~int(SOLVER_LIMITS)).any()
    return q.reshape(n, steps, model.nq), counts.reshape(n, steps, model.ngeom), solver


def errors(actual, expected, joints, cube):
    delta = actual - expected
    arm = np.abs(delta[:, :, joints]).max(axis=2)
    mm = 1000 * np.linalg.norm(delta[:, :, cube:cube+3], axis=2)
    return arm, mm


def report(model, trace, ref, gpu, q, counts, flags):
    cube = model.joint("cube_joint").qposadr[0]
    joints = trace["joints"]
    arm, mm = errors(gpu[:, 1:], ref["cpu"][:, 1:], joints, cube)
    worst = np.argsort(arm[:, -1])[::-1][:6]
    print("worst rows", worst, "max final rad", arm[worst, -1],
          "rows above 0.01", (arm[:, -1] > 0.01).sum())
    print("free peak mm", mm.max(), "final peak mm", mm[:, -1].max(),
          "rows ever above 1mm", (mm.max(axis=1) > 1).sum())
    print("pickup endpoints mm", 1000 * gpu[trace["pickups"], -1, cube+2])
    mismatch = counts != ref["counts"]
    box = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
    local_arm, local_mm = errors(q, ref["cpu"][:, 1:], joints, cube)
    print("counts differ", mismatch.any(axis=2).sum(), "box counts differ",
          mismatch[:, :, box].any(axis=2).sum(), "solver limits", (flags[:, 1] != 0).sum())
    print("isolated >0.1mm", (local_mm > 0.1).sum(), "also count mismatch",
          ((local_mm > 0.1) & mismatch.any(axis=2)).sum(), "isolated >1mrad",
          (local_arm > 0.001).sum(), "max mm", local_mm.max())
    print("first-step errors >0.1mm", np.flatnonzero(local_mm[:, 0] > 0.1),
          "later errors >0.1mm with count mismatch",
          ((local_mm[:, 1:] > 0.1) & mismatch[:, 1:].any(axis=2)).sum(),
          "mismatched non-box geoms", np.flatnonzero(mismatch.any(axis=(0, 1)) & ~box))
    # Among the largest endpoint errors, identify the first contact divergence
    # and inspect the peak isolated arm error even if the free rollout differs.
    for i in worst:
        first_touch = np.flatnonzero(ref["counts"][i].any(axis=1))
        first_mm = np.flatnonzero(mm[i] > 1)
        first_count = np.flatnonzero(mismatch[i].any(axis=1))
        k = local_arm[i].argmax()
        print("row", i, "first touch / count mismatch / >1mm", first_touch[:1],
              first_count[:1], first_mm[:1], "peak local arm step", k,
              "geom and CPU/GPU counts",
              [(int(g), int(ref["counts"][i, k, g]), int(counts[i, k, g]))
               for g in np.flatnonzero(mismatch[i, k])])


@pytest.mark.parametrize("variant", ["default", "strict", "single", "primitive"])
def test_warp_parity(trace, reference, variant):
    wp.set_device("cuda:0")
    model = mujoco.MjModel.from_xml_path(str(trace["xml"]))
    if variant == "single":
        # Warp still uses multi-contact for box pairs under this flag.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    elif variant == "primitive":
        # Warp 4.2 routes box pairs from convex CCD to its primitive collision
        # path under this flag. Keep the CPU reference and mesh multiccd intact.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    m = mjw.put_model(model)
    m.opt.warn_overflow &= ~SOLVER_LIMITS
    if variant == "strict":
        m.opt.tolerance.fill_(model.opt.tolerance)
    print(variant, "tolerance CPU/Warp", model.opt.tolerance, m.opt.tolerance.numpy())
    q, counts, flags = isolated_steps(model, m, trace, reference)
    gpu = free_replay(model, m, trace)
    report(model, trace, reference, gpu, q, counts, flags)
    if variant == "default":
        np.savez(OUT / "parity.npz", cpu=reference["cpu"], v=reference["v"],
                 warm=reference["warm"], act=reference["act"], counts=reference["counts"],
                 gpu=gpu)
    np.savez(OUT / f"parity_{variant}.npz", q=q, counts=counts, gpu=gpu)
