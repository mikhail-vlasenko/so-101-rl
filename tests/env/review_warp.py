"""Opt-in GPU replay of review_warp_cpu.py traces. See research/warp-bench.md."""
from pathlib import Path
from statistics import median
from time import perf_counter

from hydra import compose, initialize
import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.types import vec6
import numpy as np
import pytest
import torch
import warp as wp

from src.surface_cloud import OCCLUDER_GEOMGROUP
from src.servo_profile import ServoProfile
from src.warp_drive import Drive
from src.warp_lift import LiftScore

OUT = Path("outputs/warp_bench")
SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS


@wp.kernel
def _control(ctrl: wp.array2d[float], trace: wp.array3d[float], index: wp.array[int]):
    w, j = wp.tid()
    ctrl[w, j] = trace[index[0], w % trace.shape[1], j]


@wp.kernel
def _advance(index: wp.array[int]):
    index[0] += 1


@wp.kernel
def _record(raw: wp.array2d[float], history: wp.array3d[float], index: wp.array[int]):
    w, j = wp.tid()
    history[w, index[0], j] = raw[w, j]


class Replay:
    def __init__(self, task, n, drive=False, primitive_boxes=False):
        wp.set_device("cuda:0")
        with np.load(OUT / f"{task}.npz") as f:
            self.trace = t = dict(f)
        self.n = n
        self.ticks = int(t["ticks"])
        count, steps, _ = t["ctrl"].shape
        assert n % count == 0 and steps % self.ticks == 0
        self.substeps = steps // self.ticks
        self.model = model = mujoco.MjModel.from_xml_path(str(t["xml"]))
        if primitive_boxes:
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        self.m = mjw.put_model(model, batch_sizes={"body_pos": count} if len(t["rings"]) else {})
        self.m.opt.warn_overflow &= ~SOLVER_LIMITS
        if len(t["rings"]):
            pos = self.m.body_pos.numpy()
            pos[:, model.body("ring").id] = t["rings"]
            self.m.body_pos.assign(pos)
        # Constraint capacity must cover loaded jaws and wall contacts.
        rows = {"pickplace": 192, "contact": 320, "lift": 96, "reach": 96}
        self.d = mjw.make_data(model, nworld=n, nconmax=24, njmax=rows[task])
        if len(t["rings"]):
            # Warp caches world-welded geoms at make_data, before the ring is randomized.
            ring = model.body("ring")
            walls = np.flatnonzero(model.geom_bodyid == ring.id)
            geom_pos = self.d.geom_xpos.numpy()
            geom_pos[:, walls] += np.tile(t["rings"] - ring.pos, (n//count, 1))[:, None, :]
            self.d.geom_xpos.assign(geom_pos)
        self.q = wp.array(np.tile(t["q"], (n//count, 1)), dtype=float)
        self.act = wp.array(np.tile(t["act"], (n//count, 1)), dtype=float)
        self.drive = None
        if drive:
            # These CPU traces come from the separate SB3 controller.
            self.drive = Drive(model, self.m, n, float(t["scale"]), self.substeps, ServoProfile(model.nu))
            self.commands = wp.array(t["commands"], dtype=float)
            self.initial = wp.array(np.tile(t["act"], (n//count, 1)), dtype=wp.float64)
            self.start = wp.array(np.tile(t["raw"][:, 0], (n//count, 1)), dtype=float)
            self.history = wp.empty(t["raw"][:, 1:].shape)
            self.stream = wp.stream_to_torch(wp.get_stream())
        else:
            self.ctrl = wp.array(np.ascontiguousarray(t["ctrl"].transpose(1, 0, 2)), dtype=float)
        self.index = wp.zeros(1, dtype=int)
        self.reset()
        if len(t["rings"]):
            mjw.fwd_kinematics(self.m, self.d)
            np.testing.assert_allclose(self.d.geom_xpos.numpy()[:count, walls],
                                       t["rings"][:, None, :] + model.geom_pos[walls], atol=1e-7)

    def reset(self):
        self.index.zero_()
        mjw.reset_data(self.m, self.d)
        wp.copy(self.d.qpos, self.q)
        wp.copy(self.d.act, self.act)
        if self.drive:
            with torch.cuda.stream(self.stream):
                self.drive.reset(wp.to_torch(self.initial), wp.to_torch(self.start))

    def step(self):
        if self.drive:
            wp.launch(_control, self.drive.shape, inputs=[self.drive.actions, self.commands, self.index])
            self.drive.compute()
            wp.launch(_record, (self.history.shape[0], self.model.nu),
                      inputs=[self.drive.raw, self.history, self.index])
            for k in range(self.substeps):
                wp.copy(self.d.ctrl, self.drive.out[k])
                mjw.step(self.m, self.d)
            wp.launch(_advance, 1, inputs=[self.index])
            return
        for _ in range(self.substeps):
            wp.launch(_control, self.d.ctrl.shape, inputs=[self.d.ctrl, self.ctrl, self.index])
            mjw.step(self.m, self.d)
            wp.launch(_advance, 1, inputs=[self.index])

    def check(self):
        if self.drive:
            assert self.index.numpy()[0] == self.ticks
            diff = self.history.numpy() - self.trace["raw"][:, 1:]
            np.testing.assert_array_equal(diff, 0)
        else:
            assert self.index.numpy()[0] == self.substeps * self.ticks
        flags, counts = np.unique(self.d.overflow.numpy(), return_counts=True)
        print("solver flags", flags, counts)
        assert not (flags & ~int(SOLVER_LIMITS)).any()
        q = self.d.qpos.numpy()
        assert np.isfinite(q).all()
        joints = self.trace["joints"]
        ref = self.trace["final"]
        error = np.abs(q[:, joints].reshape(-1, *ref[:, joints].shape) - ref[:, joints])
        print("final joint abs rad p50/p99/max", np.percentile(error, [50, 99, 100]))
        if self.trace["pickups"].size:
            z = self.model.joint("cube_joint").qposadr[0] + 2
            print("pickup endpoints CPU", ref[self.trace["pickups"], z],
                  "GPU", q[self.trace["pickups"], z])
        np.testing.assert_allclose(self.d.time.numpy(), self.ticks * self.substeps *
                                   self.model.opt.timestep, rtol=2e-5)


def measure(name, batch, capture=None, score=None, second=None):
    batches = [batch] if second is None else [batch, second]
    worlds = sum(b.n for b in batches)
    assert all(b.ticks == batch.ticks for b in batches)

    def reset():
        for b in batches:
            b.reset()
        if score:
            score.reset()

    def step():
        for b in batches:
            b.step()
        if score:
            score.step()
        if capture:
            capture()

    reset()
    step()
    wp.synchronize()
    with wp.ScopedCapture() as graph:
        step()
    rates = []
    for _ in range(4):
        wp.synchronize()
        start = perf_counter()
        reset()
        for _ in range(batch.ticks):
            wp.capture_launch(graph.graph)
        wp.synchronize()
        rates.append(worlds * batch.ticks / (perf_counter()-start))
        for b in batches:
            flags = b.d.overflow.numpy()
            assert not (flags & ~int(SOLVER_LIMITS)).any()
    print("SPS", name, worlds, round(median(rates[1:])), rates[1:], flush=True)
    for b in batches:
        b.check()


@pytest.mark.parametrize("task", ["lift", "reach", "pickplace"])
@pytest.mark.parametrize("worlds", [512, 2048, 8192])
def test_physics(task, worlds):
    measure(task, Replay(task, worlds))


def test_multitask():
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=multitask"])
    n = 8192
    lift = round(n * cfg.lift_ratio)
    measure("multitask_drive", Replay("lift", lift, drive=True),
            second=Replay("pickplace", n-lift, drive=True))


@pytest.mark.parametrize("task", ["lift", "reach", "pickplace", "contact"])
def test_drive(task):
    if task == "contact" and not (OUT / "contact.npz").exists():
        pytest.skip("Optional BPS command trace unavailable")
    measure(task + "_drive", Replay(task, 2048 if task == "contact" else 8192, drive=True))


def test_contact():
    if not (OUT / "contact.npz").exists():
        pytest.skip("Optional BPS command trace unavailable")
    measure("contact", Replay("contact", 2048))


@wp.kernel
def _project(xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat], cube: int,
             offsets: wp.array[wp.vec3], normals: wp.array[wp.vec3],
             cameras: wp.array[wp.vec3], matrices: wp.array[wp.mat33],
             intrinsics: wp.array[vec6], origins: wp.array2d[wp.vec3],
             directions: wp.array2d[wp.vec3], ranges: wp.array2d[float],
             active: wp.array2d[bool]):
    w, r = wp.tid()
    i = r % offsets.shape[0]
    c = r // offsets.shape[0]
    rotation = quat_to_mat(xquat[w, cube])
    ray = xpos[w, cube] + rotation @ offsets[i] - cameras[c]
    cam = wp.transpose(matrices[c]) @ ray
    k = intrinsics[c]
    z = -cam[2]
    u = k[0] * cam[0] + k[2] * z
    v = -k[1] * cam[1] + k[3] * z
    valid = (wp.dot(rotation @ normals[i], ray) < 0.0 and z > 0.0 and
             u >= 0.0 and u < k[4]*z and v >= 0.0 and v < k[5]*z)
    active[w, r] = valid
    if valid:
        origins[w, r] = cameras[c]
        directions[w, r] = wp.normalize(ray)
        ranges[w, r] = wp.length(ray)


@wp.kernel
def _occlusion(active: wp.array2d[bool], hit: wp.array2d[float],
               ranges: wp.array2d[float], visible: wp.array2d[bool]):
    w, r = wp.tid()
    visible[w, r] = active[w, r] and (hit[w, r] < 0.0 or hit[w, r] >= ranges[w, r])


def surface_capture(batch, dense):
    m, d, model, t = batch.m, batch.d, batch.model, batch.trace
    groups = np.flatnonzero(OCCLUDER_GEOMGROUP).tolist()
    rc = mjw.create_render_context(model, batch.n, cam_active=[], enabled_geom_groups=groups)
    cube = model.geom("cube_geom")
    count = len(t["points"]) if dense else int(t["live_count"])
    shape = (batch.n, len(t["pos"])*count)
    offsets = wp.array(t["points"][:count] * cube.size, dtype=wp.vec3)
    normals = wp.array(t["normals"][:count], dtype=wp.vec3)
    cameras = wp.array(t["pos"], dtype=wp.vec3)
    matrices = wp.array(t["mat"], dtype=wp.mat33)
    intrinsics = wp.array(t["intr"], dtype=vec6)
    origins = wp.empty(shape, dtype=wp.vec3)
    directions = wp.empty(shape, dtype=wp.vec3)
    ranges = wp.empty(shape)
    active = wp.empty(shape, dtype=bool)
    exclude = wp.full(shape[1], model.body("cube").id, dtype=int)
    hits = wp.empty(shape)
    ids = wp.empty(shape, dtype=int)
    hit_normals = wp.empty(shape, dtype=wp.vec3)
    visible = wp.empty(shape, dtype=bool)
    mask = vec6(*OCCLUDER_GEOMGROUP.tolist())

    def capture():
        mjw.refit_bvh(m, d, rc)
        wp.launch(_project, shape, inputs=[d.geom_xpos, d.geom_xquat, cube.id,
                  offsets, normals, cameras, matrices, intrinsics, origins,
                  directions, ranges, active])
        mjw.rays(m, d, origins, directions, mask, True, exclude, hits, ids,
                 hit_normals, rc=rc, mask=active)
        wp.launch(_occlusion, shape, inputs=[active, hits, ranges, visible])

    batch.reset()
    mjw.fwd_kinematics(m, d)
    capture()
    ref = t["masks"].reshape(len(t["q"]), len(t["pos"]), -1)[:, :, :count]
    observed = visible.numpy()[:len(ref)].reshape(ref.shape)
    print("rays per world", active.numpy().sum(axis=1).mean(),
          "mask mismatches", (ref != observed).sum(), "of", ref.size)
    np.testing.assert_array_equal(observed, ref)
    return capture


def rgb_capture(batch, size):
    rc = mjw.create_render_context(batch.model, batch.n, cam_active=["tag_cam"],
                                   cam_res=(size, size), render_rgb=True, render_depth=False,
                                   render_seg=False, enabled_geom_groups=[0, 2])
    image = wp.empty((batch.n, size, size), dtype=wp.vec3)

    def capture():
        mjw.refit_bvh(batch.m, batch.d, rc)
        mjw.render(batch.m, batch.d, rc)
        mjw.get_rgb(rc, 0, image)

    batch.reset()
    mjw.fwd_kinematics(batch.m, batch.d)
    capture()
    samples = image[:len(batch.trace["q"])].numpy()
    assert np.isfinite(samples).all() and np.ptp(samples) > 0
    assert np.any(samples[0] != samples[1])
    return capture


@pytest.mark.parametrize("worlds", [2048, 8192])
@pytest.mark.parametrize("dense", [True, False])
def test_rays(worlds, dense):
    batch = Replay("lift", worlds)
    measure("dense+live" if dense else "live", batch, surface_capture(batch, dense))


@pytest.mark.parametrize("worlds,size", [(2048, 16), (2048, 32), (2048, 64), (2048, 128),
                                         (8192, 16), (8192, 32), (8192, 64)])
def test_rgb(worlds, size):
    batch = Replay("lift", worlds)
    measure(f"rgb{size}", batch, rgb_capture(batch, size))


@pytest.mark.parametrize("worlds,size", [(2048, 0), (2048, 32), (2048, 64), (8192, 0), (8192, 32), (8192, 64)])
def test_scored(worlds, size):
    if not (OUT / "contact.npz").exists():
        pytest.skip("Optional BPS command trace unavailable")
    batch = Replay("contact", worlds, drive=True)
    score = LiftScore(batch)
    capture = rgb_capture(batch, size) if size else None
    measure(f"scored{size}", batch, capture, score)
    ref = batch.trace["rewards"]
    actual = score.rewards.numpy()[:len(ref)]
    assert np.isfinite(actual).all() and np.isfinite(score.state.numpy()).all()
    np.testing.assert_allclose(actual[:, 0], ref[:, 0], atol=1e-4)
    print("reward abs diff", np.percentile(np.abs(actual-ref), [50, 95, 100]),
          "GPU pickups", np.flatnonzero(score.success.numpy()[:len(ref)].any(axis=1)))


def test_reward_same_contacts():
    """Separate reward implementation errors from solver trajectory drift."""
    from src.base_env import RuntimeEnvConfig
    from src.bps_lift_env import SO101LiftEnv

    if not (OUT / "contact.npz").exists():
        pytest.skip("Optional BPS command trace unavailable")
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["env=lift", "dr=none", "shaping=none"])
    batch = Replay("contact", cfg.train.n_envs, drive=True)
    score = LiftScore(batch)
    env = SO101LiftEnv(env_cfg=cfg.lift_env, cfg=RuntimeEnvConfig())
    score.reset()
    batch.step()
    score.step()
    with wp.ScopedCapture() as graph:
        batch.step()
        score.step()
    checked = 0
    lifted = 0
    for tick in range(1, batch.ticks):
        sample = tick % 20 == 0 or tick == batch.ticks - 1
        if sample:
            previous = score.prev_z.numpy()
        wp.capture_launch(graph.graph)
        if not sample:
            continue
        expected = score.rewards.numpy()
        success = score.success.numpy()
        for w in batch.trace["pickups"]:
            mjw.get_data_into(env.data, env.model, batch.d, world_id=int(w))
            # Warp exports geom pairs only. The CPU predicates read the legacy fields.
            contacts = env.data.contact
            contacts.geom1[:] = contacts.geom[:, 0]
            contacts.geom2[:] = contacts.geom[:, 1]
            cube = env._get_cube_pos()
            ee = env._get_ee_pos()
            env._on_reset(cube)
            env._prev_cube_pos[2] = previous[w]
            reward, done, _ = env._compute_step(
                ee, cube, np.linalg.norm(ee - cube), env._detect_grasp(), False)
            assert done == success[w, tick]
            assert reward == pytest.approx(expected[w, tick], abs=1e-4)
            checked += 1
            lifted += int(done)
    env.close()
    print("matched reward samples", checked, "above target", lifted)
    assert lifted > 0


@pytest.mark.parametrize("primitive", [False, True])
def test_box_timing(primitive):
    if not (OUT / "contact.npz").exists():
        pytest.skip("Optional BPS command trace unavailable")
    name = "primitive" if primitive else "convex"
    measure(name, Replay("contact", 2048, primitive_boxes=primitive))
