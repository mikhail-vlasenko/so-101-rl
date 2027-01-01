"""Opt-in contact and geometry checks with isolated camera and drive effects."""
import copy

import mujoco
import numpy as np
import pytest
import torch
import warp as wp

from src.control.units import SERVO_RAW_UNIT_RAD
from src.evaluation.metrics import compare, sustained
from src.evaluation.recovery import Recovery
from src.policy.model import policy
from src.policy.settings import config
from src.sim.contacts import contacts, grasped
from src.sim.env import setup, ANGLE_SCALE, ERROR_SCALE, LiftEnv
from src.training.ppo import PPO


def scene(*overrides):
    # Immediate, noiseless observation for geometry checks. Enable specific
    # effects in the tests that measure them.
    return config(["lift.worlds=64", "lift.bank_size=512", "lift.dr.scale=0",
                   "lift.latency.enabled=false", "lift.hiwonder.enabled=false",
                   "lift.episode_ticks=null", "lift.reward.narrow=0", *overrides])


@pytest.fixture(scope="module")
def cfg():
    return scene("lift.ppo.batch=384")


@pytest.fixture(scope="module")
def env(cfg):
    setup(cfg.lift.seed)
    return LiftEnv(cfg, evaluation=True)


def test_loaded_faces_and_retention():
    loads = torch.zeros(4, 2, 6)
    loads[:, 0, 0] = 1
    loads[[0, 3], 1, 1] = 1
    loads[1, 1, 2] = 1
    assert grasped(loads, torch.tensor([0., 0., 0., 1.])).tolist() == [True, False, False, False]
    contact = torch.ones(119, 2, dtype=torch.bool)
    contact[59, 0] = False
    assert sustained(contact, 60).any(0).tolist() == [False, True]


def test_pairs_exclude_contacts_and_measure_direction():
    common = dict(initial=np.zeros((3, 5)), half=np.ones((3, 3)), sign=np.array([-1, 1, 1]),
                  valid=np.ones(3, bool), success=np.zeros(3, bool), obs=np.zeros((2, 3, 6)))
    shifted = dict(common, valid=np.array([True, True, False]), success=np.array([True, False, True]),
                   obs=common["obs"].copy())
    shifted["obs"][1, :, 3] = [-0.01, 0.01, -1]
    result, eligible = compare(dict(live=common, frozen=common, shift_live=shifted, shift_frozen=common))
    assert eligible.tolist() == [True, True, False]
    assert result["advantage"] == 0.5
    assert result["correction_mm"] == [0, 10]


def test_wrist_observation(env):
    env.reset()
    np.testing.assert_array_equal(env.rc.cam_id_map.numpy(), [env.model.camera("wrist").id])
    assert env.model.camera("wrist").bodyid[0] == env.model.body("gripper").id
    assert env.rgb.shape == (env.n, env.w.size, env.w.size, 3)
    assert 0 <= env.rgb.min() and env.rgb.max() <= 1
    assert (env.workspace.visible_pixels(env) >= env.w.workspace.min_pixels).all()
    state, critic = env.observe()
    assert state.shape == (env.n, 24)
    assert not env.actions.any()
    before = env.rgb.clone()
    # Remove the sponge from view and verify it actually changes policy RGB
    # at the pixels Warp labeled, even for partially occluded starts.
    mask = env.workspace.sponge_pixels(env).reshape(before.shape[:3])
    env.xyz[:, 2] = -1
    env.render()
    after, extra = env.observe()
    assert torch.equal(state, after)
    assert not torch.equal(critic, extra)
    assert (((env.rgb != before).any(-1) & mask).flatten(1).sum(1) >= env.w.workspace.min_pixels).all()
    env.reset()
    assert not env.success.any()
    assert not env.v.any()


@pytest.mark.parametrize("payload_scale", [0, .5, 1])
def test_live_drive(payload_scale):
    cfg = scene()
    cfg.lift.mount.enabled = cfg.lift.checker.enabled = bool(payload_scale)
    if payload_scale:
        cfg.lift.mount.board_kg *= payload_scale
        cfg.lift.mount.lens_kg *= payload_scale
    setup(cfg.lift.seed)
    env = LiftEnv(cfg, evaluation=True)
    env.reset()
    lim = env.drive.limiter
    pos = env.q[0, env.joints].cpu().double().numpy()
    lim.reset(pos)
    profile = copy.deepcopy(env.drive.profile)
    profile.reset(pos)
    matched_profile = copy.deepcopy(env.drive.profile)
    matched_profile.reset(pos)
    previous = pos
    history = np.empty((0, env.model.nu), dtype=np.float32)
    peak_drift = 0.
    peak_target = 0.
    rng = np.random.default_rng(515)
    for _ in range(12):
        actions = rng.uniform(-1, 1, (env.n, env.model.nu)).astype(np.float32)
        _, target, ctrl = lim.policy_tick(pos, actions[0], history, profile, env.steps)
        pos = target
        env.step(torch.as_tensor(actions, device="cuda"))
        np.testing.assert_array_equal(env.drive.raw.numpy()[0], lim.previous_raw)
        # Isolate gravity compensation (Warp uses float32 bias forces) from the
        # profile's square-root braking law near zero remaining distance.
        applied = env.drive.target.numpy()[0].copy()
        np.testing.assert_allclose(applied, target, atol=1e-6, rtol=0)
        matched = matched_profile.tick(previous, applied, env.steps, env.model.opt.timestep)
        previous = applied
        actual = env.drive.out.numpy()[:, 0]
        np.testing.assert_allclose(actual, matched, atol=1e-6, rtol=0)
        peak_target = max(peak_target, np.abs(applied-target).max())
        peak_drift = max(peak_drift, np.abs(actual-ctrl).max())
        _, grip, high = env.substeps()
        assert high.shape == (env.steps, env.n)
        assert not (high & ~grip).any()
    print(f"{payload_scale=} max target gap {peak_target:.3g} rad, profile drift {peak_drift:.3g} rad")
    # Independent gravity estimates can change which substep starts braking.
    # Bound accumulated drift in encoder counts, keeping the matched test above.
    assert peak_drift < SERVO_RAW_UNIT_RAD * (1 if payload_scale else .01)
    env.check()
    env.reset()
    assert not wp.to_torch(env.drive.vel).any()


def test_one_update(cfg):
    sim = LiftEnv(cfg)
    sim.reset()
    net = policy(sim)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lift.ppo.lr)
    before = net.image[0].weight.detach().clone()
    learner = PPO(net, cfg.lift.ppo)
    batch, metrics = learner.collect(sim)
    stats = learner.update(opt, batch)
    assert all(x.isfinite() for x in (*metrics.values(), *stats.values()))
    assert not torch.equal(before, net.image[0].weight)


def test_alignment_labels_and_update():
    cfg = scene("lift.ppo.batch=384", "lift.dr.scale=1")
    sim = LiftEnv(cfg)
    sim.reset()
    net = policy(sim)
    _, critic = sim.observe()
    data = mujoco.MjData(sim.model)
    for q, half, labels in zip(sim.q.cpu().numpy(), sim.half.cpu().numpy(),
                               critic[:, -8:].cpu().numpy(), strict=True):
        data.qpos[:] = q
        mujoco.mj_kinematics(sim.model, data)
        local = data.xmat[sim.gripper_id].reshape(3, 3).T
        axes = local @ data.xmat[sim.model.geom_bodyid[sim.obj]].reshape(3, 3)
        offset = local @ (q[sim.cube_index:sim.cube_index+3]-data.site_xpos[sim.ee_id])
        axis = axes[:, np.abs(axes[0]).argmax()]
        expected = np.r_[np.clip(offset/.025, -3, 3), np.abs(axes) @ half/.01-2,
                         2*axis[1:]*np.sign(axis[0])]
        np.testing.assert_allclose(labels, expected, atol=3e-5)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lift.ppo.lr)
    learner = PPO(net, cfg.lift.ppo)
    batch, metrics = learner.collect(sim)
    stats = learner.update(opt, batch)
    assert all(x.isfinite() for x in (*metrics.values(), *stats.values()))
    assert net.gru.weight_ih_l0.grad.norm() > 0


def test_approach_width_shaping():
    cfg = scene("lift.reward.narrow=0.4", "lift.reward.table=0", "lift.reward.table_per_n=0",
                "lift.reward.slide_per_m=0", "lift.reward.reach=0", "lift.reward.grip=0",
                "lift.reward.lift=0")
    sim = LiftEnv(cfg)
    sim.reset()
    r = cfg.lift.reward
    reward = sim.step(torch.zeros_like(sim.actions))
    center_distance = (sim.xyz-sim.ee).norm(dim=1)
    width = 2*(sim.alignment()[:, 3]+2)*.01
    assert (width < r.span_m).any() and (width > r.span_m).any()
    expected = r.narrow*(1-width/r.span_m)*torch.exp(-(center_distance/(2*r.reach_width)).square())
    torch.testing.assert_close(reward, torch.where(sim.grasp, 0., expected))


@torch.no_grad()
def test_recovery_uses_feedback_only(env):
    env.reset()
    state, _ = env.observe()
    net = policy(env)
    wrapper = Recovery(net, env)
    cfg = env.w.recovery
    expected = net.mean(env.rgb, state)
    torch.testing.assert_close(wrapper.mean(env.rgb, state), expected)
    torch.testing.assert_close(wp.to_torch(wrapper.fk.site_xpos)[:, env.ee_id], env.ee)
    # Force just one measured angle below the empty threshold. Neither
    # physical state nor contact labels change while the policy is queried.
    empty = state.clone()
    empty[0, 5] = (cfg.empty_rad-.01-env.origin[-1])*ANGLE_SCALE
    for i in range(cfg.reopen_ticks):
        act = wrapper.mean(env.rgb, state if i else empty)
        torch.testing.assert_close(act[0], wrapper.action)
        torch.testing.assert_close(act[1:], expected[1:])
    torch.testing.assert_close(wrapper.mean(env.rgb, state), expected)
    assert wrapper.attempts.sum() == 1
    # The same apparent load below the hold height must leave lift actions intact.
    blocked = state.clone()
    blocked[:, -1] = -ERROR_SCALE*(cfg.loaded_error_rad+.01)
    out = wrapper.mean(env.rgb, blocked)
    high = env.ee[:, 2] > cfg.hold_height_m
    assert high.any() and (~high).any()
    assert not out[high, :-1].any()
    assert (out[high, -1] > 0).all()
    torch.testing.assert_close(out[~high], net.mean(env.rgb, blocked)[~high])
    assert not env.actions.any()


def test_workspace_geometry(env):
    cfg = env.w.workspace
    torch.manual_seed(env.w.eval_seed)
    env.reset()
    initial, half = env.q.clone(), env.half.clone()
    assert ((half[:, 1:] < half[:, :-1]) & (half[:, 1:] > 0)).all()
    assert ((half-env.workspace.nominal).abs() <= cfg.size_jitter/2).all()
    assert (half.std(0) > 0).all()
    assert not wp.to_torch(env.workspace.blocked).any()
    for pos, lo, hi in [(env.ee, cfg.ee_low, cfg.ee_high),
                        (env.xyz[:, :2], cfg.xy_low, cfg.xy_high)]:
        assert (pos >= torch.tensor(list(lo), device="cuda")).all()
        assert (pos <= torch.tensor(list(hi), device="cuda")).all()
    camera = wp.to_torch(env.d.cam_xpos)[:, env.model.camera("wrist").id]
    assert (camera[:, 2] >= cfg.camera_clearance).all()
    assert ((camera-env.xyz).norm(dim=1) >= cfg.camera_clearance+half.norm(dim=1)).all()

    rotations = np.empty((env.n, 9))
    for matrix, quat in zip(rotations, env.sponge[:, 3:].cpu().double().numpy(), strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
    vertical = rotations[:, 6:]
    assert len(np.unique(vertical.round(), axis=0)) == 6
    height = (np.abs(vertical) * half.cpu().numpy()).sum(axis=1)
    np.testing.assert_allclose(height, env.xyz[:, 2].cpu(), atol=1e-7)
    torch.testing.assert_close(env.workspace.radius, half.norm(dim=1))
    torch.testing.assert_close(wp.to_torch(env.m.geom_aabb)[:, env.obj, 1], half)
    torch.testing.assert_close(env.workspace.tag_z, half[:, 2])
    env.step(torch.zeros_like(env.actions))
    torch.testing.assert_close(env.half, half)
    # The physical support height follows the resized resting face.
    assert (env.xyz[:, 2]-env.base_z).abs().max() < 0.001
    env.reset()
    assert not torch.equal(env.half, half)
    torch.manual_seed(env.w.eval_seed)
    env.reset()
    torch.testing.assert_close(env.q, initial)
    torch.testing.assert_close(env.half, half)


def test_table_normals():
    """Sum loaded points in either geom order, ignoring the sponge and positive gaps."""
    wp.set_device("cuda:0")
    # Geom 0 is the floor, geom 1 is the sponge, and 2, 3 are the arm.
    pairs = wp.array([[2, 0], [0, 3], [0, 1], [3, 0], [0, 2], [0, 2]], dtype=wp.vec2i)
    n = len(pairs)
    flags = wp.zeros(2, dtype=int)
    normal = wp.zeros(2)
    inputs = [wp.array([n], dtype=int), wp.array([0, 0, 0, 0, 1, 0], dtype=int),
              pairs, wp.zeros(n, dtype=wp.mat33),
              wp.array([0., -.001, -.001, .001, 0., 0.], dtype=float),
              wp.array([[0], [3], [4], [4], [-1], [99]], dtype=int),
              wp.array([[2., 11., 13., 3., 17.], [1., 1., 1., 1., 1.]], dtype=float),
              wp.zeros((2, 4), dtype=wp.quat), wp.array([-1, -1, 0, 1], dtype=int), wp.full(2, 1, dtype=int), 0,
              flags, wp.zeros((2, 2, 6))]
    wp.launch(contacts, n, inputs=[*inputs, normal, None, None])
    np.testing.assert_array_equal(normal.numpy(), [5., 0.])
    np.testing.assert_array_equal(flags.numpy(), [16 | 4, 16])
    flags.zero_()
    wp.launch(contacts, n, inputs=[*inputs, None, None, None])  # Throughput probe omits force output.
    np.testing.assert_array_equal(flags.numpy(), [16 | 4, 16])


def test_table_and_drag_costs():
    cfg = scene("lift.reward.table=0.1", "lift.reward.table_per_n=0.05",
                "lift.reward.slide_per_m=10")
    env = LiftEnv(cfg)
    env.reset()
    # Position the arm directly above a flat nominal sponge so lowering hits
    # the table and drags the sponge within the 20-tick probe.
    env.half.copy_(env.workspace.nominal.expand_as(env.half))
    env.workspace.resize(env)
    env.base_z.fill_(float(env.workspace.nominal[2]))
    env.xyz[:, 0] = 0.218
    env.xyz[:, 1] = 0.0
    env.xyz[:, 2] = env.base_z
    yaw = torch.full((env.n,), 0.76, device="cuda")
    env.sponge[:, 3:] = torch.stack([yaw.cos(), torch.zeros_like(yaw), torch.zeros_like(yaw), yaw.sin()], 1)
    q, raw = env._pose_bank(np.array([list(cfg.lift.arm_low)])).chunk(2, 1)
    q, raw = q.expand(env.n, -1).contiguous(), raw.expand(env.n, -1).contiguous()
    env.q[:, env.joints] = q
    wp.to_torch(env.d.act).copy_(q)
    wp.to_torch(env.d.ctrl).copy_(q)
    env.drive.reset(q, raw)
    env.render()
    r = cfg.lift.reward
    env.step(torch.zeros_like(env.actions))
    assert not env.table_contact.any() and not env.table_peak_n.any()
    touched = moved = brief = False
    # Lower and then lift the jaws, including contacts ending before tick boundaries.
    for i in range(20):
        xy = env.xyz[:, :2].clone()
        action = torch.tensor([0., .20, .42, -.62, 0., -.65], device="cuda")
        if i >= 10:
            action.neg_()
        reward = env.step(action.expand_as(env.actions))
        assert not env.success.any()
        distance2 = (env.ee-env.xyz).square().sum(1)
        lift = ((env.xyz[:, 2]-env.base_z)/(env.height-env.base_z)).clamp(0, 1)
        acquisition = (r.reach*torch.exp(-distance2/r.reach_width**2) + r.grip*env.grasp
                       + r.lift*lift*env.grasp*env.free - r.effort*action.square().sum())
        slide = torch.where(env.free, 0., (env.xyz[:, :2]-xy).norm(dim=1))
        history = (wp.to_torch(env.flag_buffer) & 16) != 0
        contact = history.any(0)
        forces = wp.to_torch(env.table_buffer)
        assert not forces[~history].any()
        peak = forces.amax(0)
        torch.testing.assert_close(acquisition-reward, contact*r.table + peak*r.table_per_n + slide*r.slide_per_m)
        brief |= bool((contact & ~history[-1]).any())
        touched |= bool((peak > 0).any())
        moved |= bool((slide > 1e-4).any())
    assert touched and moved and brief


def test_wrist_dr():
    cfg = scene("lift.dr.scale=1")
    env = LiftEnv(cfg, evaluation=True)
    env.reset()
    dr = env.noise_model
    assert (env.workspace.visible_pixels(env) >= env.w.workspace.min_pixels).all()
    assert not torch.equal(env.rgb, env.rendered)
    assert 0 <= env.rgb.min() and env.rgb.max() <= 1
    frame = env.rgb.clone()
    env.capture_image()
    torch.testing.assert_close(frame, env.rgb)
    q = env.q[:, env.joints].clone()
    state = env.observe()[0]
    torch.testing.assert_close(state, env.observe()[0])
    torch.testing.assert_close(state[:, :6]/4+env.origin, q+dr.bias+dr.error)
    torch.testing.assert_close(env.q[:, env.joints], q)
    quat = wp.to_torch(env.m.cam_quat)[:, dr.cam].clone()
    nominal = torch.tensor(env.model.cam_quat[dr.cam], device="cuda", dtype=quat.dtype)
    angles = 2*torch.acos((quat @ nominal).abs().clamp_max(1)).rad2deg()
    assert angles.std() > 0 and angles.max() < cfg.lift.dr.angle_deg + 1e-3
    shift = wp.to_torch(env.m.cam_pos)[:, dr.cam]-dr.origin
    assert 0 < shift.abs().max() <= cfg.lift.dr.position_m
    offset, noise = dr.bias.clone(), dr.error.clone()
    env.step(torch.zeros_like(env.actions))
    torch.testing.assert_close(wp.to_torch(env.m.cam_quat)[:, dr.cam], quat)
    torch.testing.assert_close(offset, dr.bias)
    assert not torch.equal(noise, dr.error)
    torch.testing.assert_close(dr.velocity_error, (dr.error-noise)/dr.interval)
    env.reset()
    assert not torch.equal(dr.bias, offset)


def test_mounted_workspace(env):
    cfg = env.w.mount
    env.reset()
    assert env.model.body("wrist_payload").mass[0] == pytest.approx(
        cfg.bracket_kg + cfg.board_kg + cfg.lens_kg)
    assert env.model.geom("cube_geom").group[0] == 3
    assert env.w.checker.enabled
    foam, scrub = env.workspace.layers
    sizes = wp.to_torch(env.m.geom_size)
    centers = wp.to_torch(env.m.geom_pos)
    torch.testing.assert_close(sizes[:, foam, :2], env.half[:, :2])
    torch.testing.assert_close(sizes[:, scrub, :2], env.half[:, :2])
    torch.testing.assert_close(sizes[:, foam, 2]+sizes[:, scrub, 2], env.half[:, 2])
    torch.testing.assert_close(centers[:, foam, 2]-sizes[:, foam, 2], -env.half[:, 2])
    torch.testing.assert_close(centers[:, scrub, 2]+sizes[:, scrub, 2], env.half[:, 2])
    for layer in (foam, scrub):
        assert (env.workspace.seg[..., 0] == layer).any()
    light = env.lighting
    assert light.direction[:, 0].std() > 0
    assert light.diffuse[:, 0].std() > 0
    assert light.table[:, 0].std() > 0
    assert (light.direction[:, 2] < 0).all()
    torch.testing.assert_close(wp.to_torch(env.d.light_xdir)[:, 0], light.direction)
    first = env.rgb.clone()
    env.render()
    torch.testing.assert_close(env.rgb, first)
    light.reset()
    env.render()
    assert (env.rgb-first).abs().mean() > 0.001
