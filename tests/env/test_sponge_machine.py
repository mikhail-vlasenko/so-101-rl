"""Balanced memory cases and test-only reachability witnesses for the machine."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.optimize import least_squares

pytest.importorskip("mujoco_warp")
import warp as wp

from src.evaluation.runner import evaluate
from src.policy.checkpoint import saved_config
from src.policy.model import Policy
from src.policy.settings import config
from src.sim.env import LiftEnv
from src.sim.scene import lift_scene, LAYERS
from src.sim.geometry import FOREIGN_CONTACT, SUPPORT_CONTACT, TRAY_CONTACT
from src.tasks.placement import footprint
from src.tasks.sponge_machine import Schedule, destination, EXTRA
from src.training.runner import train

ON_TRAY = SUPPORT_CONTACT | TRAY_CONTACT
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def machine(*overrides):
    return config(["recipe=sponge_machine", "lift.worlds=8", "lift.bank_size=256", *overrides])


def test_rule_and_schedule():
    cases = torch.arange(8)
    assert destination(cases//4, cases//2%2, cases%2).tolist() == [0, 1, 1, 0, 1, 0, 0, 1]
    c = machine("lift.machine.window_updates=2", "lift.machine.rule_updates=2").lift.machine
    s = Schedule(c)
    assert not s.observe(0.)
    for stage in ("deliver", "transfer", "rule"):
        assert not s.observe(1.) and s.observe(1.)
        assert s.stage == stage
    assert s.strength == .5
    assert not s.observe(1.) and s.strength == 1.
    for ticks in c.delay_ticks[1:]:
        assert not s.observe(1.) and s.observe(1.)
        assert s.stage == "delay" and s.ticks == ticks
    assert not s.observe(1.) and not s.observe(1.)


def test_pre_shaping_checkpoint(tmp_path):
    settings = OmegaConf.to_container(machine().lift, resolve=True)
    del settings["machine"]["reward"]["set_down"]
    del settings["machine"]["single_tray"]
    OmegaConf.save(settings, tmp_path/"config.yaml")
    saved = saved_config(tmp_path).lift.machine
    assert saved.reward.set_down == 0. and not saved.single_tray


def test_lift_transfer():
    old = Policy(config(["recipe=staged"]).lift, 24, 48)
    new = Policy(machine().lift, 24, 48+EXTRA)
    new.initialize(old.state_dict())
    rgb, state, critic = torch.rand(3, 64, 64, 3), torch.randn(3, 24), torch.randn(3, 48)
    torch.testing.assert_close(old(rgb, state), new(rgb, state))
    extra = torch.cat([critic[:, :-8], torch.rand(3, EXTRA), critic[:, -8:]], 1)
    torch.testing.assert_close(old.critic(critic), new.critic(extra))


def pose(model, cfg, y, z, jaw):
    """Vertical gripper with the closing axis along X at each lane."""
    data = mujoco.MjData(model)
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    def residual(q):
        data.qpos[joints] = [*q, jaw]
        mujoco.mj_kinematics(model, data)
        ee = data.site("gripperframe").xpos
        rot = data.body("gripper").xmat
        return [ee[0]-cfg.lift.machine.center_x, ee[1]-y, ee[2]-z, .005*rot[2], .005*rot[5], .1*rot[3]]

    result = least_squares(residual, cfg.lift.arm_high[:5], bounds=model.actuator_ctrlrange[:5].T)
    assert np.linalg.norm(result.fun[:3]) < .001, result
    return np.r_[result.x, jaw]


def test_lane_access_and_support():
    cfg = machine()
    c = cfg.lift.machine
    m = lift_scene(cfg.lift).compile()
    joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    for y in (c.pitch, 0., -c.pitch):
        d = mujoco.MjData(m)
        d.qpos[joints] = d.act[:] = d.ctrl[:] = pose(m, cfg, y, .115, .82)
        sponge = d.joint("cube_joint").qpos
        sponge[1] = y
        sponge[3:] = [2**-.5, 0, 0, 2**-.5]
        start = sponge.copy()
        mujoco.mj_step(m, d, nstep=75)
        np.testing.assert_allclose(sponge, start, atol=.001)
        pairs = [{m.geom(a).name, m.geom(b).name} for a,b in d.contact.geom]
        assert pairs and all(pair == {"machine_base", "cube_geom"} for pair in pairs)
        for z in np.linspace(.115, start[2], 12):
            d.qpos[joints] = pose(m, cfg, y, z, .82)
            mujoco.mj_forward(m, d)
            assert all(m.geom("cube_geom").id in pair for pair in d.contact.geom), d.contact.geom


@gpu
def test_machine_reset():
    cfg = machine("lift.machine.stage=rule")
    env = LiftEnv(cfg)
    env.reset()
    task = env.machine
    assert env.randomization == 0. and not env.latency and not env.noise_model
    assert env.limit == 450 and env.n*env.limit == cfg.lift.ppo.batch
    assert task.case.sort().values.tolist() == list(range(8))
    assert (env.workspace.visible_pixels(env) >= cfg.lift.workspace.min_pixels).all()
    assert ((env.xyz[:, 1] < 0).long() == task.source).all()
    state, critic = env.observe()
    assert state.shape == (env.n, 24) and critic.shape == (env.n, 48+EXTRA)
    torch.testing.assert_close(critic[:, -8:], env.alignment())
    before = env.rgb.clone()
    labels = task.memory_labels()
    assert labels.shape == (env.n, 5) and not labels[:, -1].any()
    task.outgoing ^= 1
    task.target ^= 1
    torch.testing.assert_close(task.memory_labels(), labels)
    torch.testing.assert_close(env.observe(), (state, critic))
    torch.testing.assert_close(env.rgb, before)
    if "MACHINE_PREVIEW" in os.environ:
        from PIL import Image
        dest = Path(os.environ["MACHINE_PREVIEW"])
        images = (env.rgb[task.case.argsort()]*255).byte().cpu().numpy()
        Image.fromarray(np.concatenate(images, axis=1)).resize((1536, 192), Image.Resampling.NEAREST).save(dest/"wrist.png")
    for _ in range(10):
        env.step(torch.zeros_like(env.actions))
    assert not env.done.any()
    env.check()


@gpu
def test_single_tray_training(tmp_path):
    pytest.importorskip("torchrl")
    parent = tmp_path/"parent.pt"
    torch.save(Policy(config(["recipe=staged"]).lift, 24, 48).state_dict(), parent)
    cfg = config(["recipe=single_tray", "lift.worlds=32", "lift.updates=2",
                  f"lift.init_checkpoint={parent}"])
    run = tmp_path/"single"
    train(run, cfg)
    row = json.loads((run/"train.jsonl").read_text().splitlines()[-1])
    assert row["stage"] == "deliver" and row["case_0/trials"] == 3
    assert row["success"] == pytest.approx((row["left_success"]+row["right_success"])/2)
    evaluate(run, [], "final.pt")
    path, = run.glob("eval_machine_final_*/metrics.json")
    result = json.loads(path.read_text())
    score, = result["history"]
    assert set(result["conditions"]) == {"dr_off"}
    assert result["conditions"]["dr_off"]["mean"]["success"] == score["success"]
    assert result["conditions"]["dr_off"]["sample"]["short"] <= result["conditions"]["dr_off"]["sample"]["success"]
    assert score["case_0/trials"] == 4
    assert score["success"] == (score["left_success"]+score["right_success"])/2
    with pytest.raises(ValueError, match="both return trays"):
        evaluate(run, ["lift.machine.stage=rule"], "final.pt")


@gpu
def test_directed_carry_only_rewards_progress_to_correct_side():
    env = LiftEnv(machine("lift.machine.stage=rule", "lift.machine.directed_carry=true"))
    env.reset()
    task = env.machine
    task.output.fill_(True)
    task.second.fill_(True)
    env.grasp.fill_(True)
    env.free.fill_(True)
    env.xyz[:] = task.center
    env.xyz[:, 1] = task.c.pitch
    env.xyz[:, 2] += task.c.lift_height
    env.ee[:] = env.xyz
    env.tick = 1
    flags = torch.zeros((env.steps, env.n), device="cuda", dtype=torch.int32)
    reward = task.step(env, flags)
    assert not env.success.any()
    advantage = reward[task.target == 0].mean() - reward[task.target == 1].mean()
    assert advantage.item() == pytest.approx(task.c.reward.carry)


@gpu
def test_single_tray_starts():
    cfg = machine("lift.worlds=128", "lift.machine.single_tray=true", "lift.machine.stage=deliver")
    env = LiftEnv(cfg)
    task = env.machine
    for _ in range(3):
        env.reset()
        assert (task.target == task.source).all()
        torch.testing.assert_close(task.memory_labels(), 2*task.source[:, None].float()-1)
        assert task.source[~task.rehearsal].bincount().tolist() == [56, 56]
        assert task.source[task.rehearsal].bincount().tolist() == [8, 8]
        xyz = wp.to_torch(env.d.geom_xpos)
        base, end, near, far = task.tray_ids
        torch.testing.assert_close(xyz[:, base, 1], task.source_y/2)
        torch.testing.assert_close(xyz[:, end, 1], 1.5*task.source_y)
        ids = env.workspace.seg[..., 0]
        visible = ((ids == end) | (ids == near) | (ids == far)).sum(1)
        assert (visible[task.output] >= cfg.lift.workspace.min_pixels).all()
        env.xyz[task.output, 1] = -task.source_y[task.output]
        task.second.fill_(True)
        env.grasp.fill_(True)
        env.free.fill_(True)
        flags = torch.full((env.steps, env.n), ON_TRAY, device="cuda", dtype=torch.int32)
        task.step(env, flags)
        assert not task.carried[task.output].any()


@gpu
@pytest.mark.parametrize("single", [False, True])
def test_physical_exchange(single):
    stage = "transfer" if single else "rule"
    cfg = machine(f"lift.machine.stage={stage}", f"lift.machine.single_tray={single}", "lift.machine.jitter_xy=0")
    env = LiftEnv(cfg)
    env.reset()
    task = env.machine
    c = cfg.lift.machine
    scale = cfg.lift_env.action_scale
    path = [(False, .115, .82, 1), (False, .020, .82, 22), (False, .020, -.10, 16),
            (False, .115, -.10, 25), (True, .115, -.10, 28), (True, .036, -.10, 20),
            (True, .036, .82, 16), (True, .115, .82, 18), (True, .115, .82, 22)]
    frames = []
    example = None
    if "MACHINE_PREVIEW" in os.environ:
        example = int((task.case == 1).nonzero()[0, 0])
    for leg in range(2):
        sides = task.source if leg == 0 else task.target
        y = torch.where(sides == 0, c.pitch, -c.pitch)
        for i, (middle, z, jaw, count) in enumerate(path):
            center = middle if leg == 0 else not middle
            offsets = [0. if center else float(v) for v in y]
            poses = {v: pose(env.model, cfg, v, z, jaw) for v in set(offsets)}
            desired, raw = env._pose_bank([poses[v] for v in offsets]).chunk(2, 1)
            if leg == 0 and i == 0:
                env.q[:, env.joints] = desired
                wp.to_torch(env.d.act).copy_(desired)
                wp.to_torch(env.d.ctrl).copy_(desired)
                env.drive.reset(desired, raw)
                env.render()
                start = desired
            for mix in np.linspace(0, 1, count):
                point = start.lerp(desired, float(mix))
                env.step(((point-env.target.float())/scale).clamp(-1, 1))
            start = desired
            if example is not None and (leg, i) in [(0, 0), (0, 4), (0, 8), (1, 8)]:
                frames.append((env.q[example].cpu().numpy(), int(task.color[example])))
        env.check()
        if leg == 0:
            assert task.accepted.all() and task.output.all()
            assert not env.done.any()
            assert (task.color == task.outgoing).all()
            if not single:
                bits = (task.memory_labels() > 0).long()
                assert torch.equal(bits[:, 1], task.incoming)
                assert torch.equal(bits[:, 2] ^ bits[:, 3], task.target)
                assert torch.equal(bits[:, 4], task.target)
    assert env.success.all() and task.correct.all()
    if single:
        assert task.metrics()["left_success"] == task.metrics()["right_success"] == 1
        for _ in range(c.window_updates):
            assert not task.schedule.observe(1.)
    assert (task.over_machine & task.on_machine & task.released).all()
    if frames:
        preview(env.model, cfg.lift.machine, frames, Path(os.environ["MACHINE_PREVIEW"]))
    env.reset()
    assert not (env.done | task.accepted | task.output | task.carried).any()
    assert not (task.over_machine | task.on_machine | task.released).any()


def preview(model, c, frames, dest):
    from PIL import Image, ImageDraw, ImageFont
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [c.center_x, 0., .062]
    cam.distance, cam.elevation, cam.azimuth = .56, -52, 180
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
    opt.sitegroup[:] = 0
    canvas = Image.new("RGB", (1280, 1040), "#152433")
    draw = ImageDraw.Draw(canvas)
    with mujoco.Renderer(model, height=470, width=640) as renderer:
        for i, (q, color) in enumerate(frames):
            data.qpos[:] = q
            for name in LAYERS:
                model.geom(name).rgba[:3] = c.colors[color]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            x, y = 640*(i%2), 520*(i//2)
            canvas.paste(Image.fromarray(renderer.render()), (x, y+50))
            label = ["Pickup", "Transport to machine", "New sponge", "Opposite tray"][i]
            draw.text((x+22, y+13), f"{i+1}    {label}", fill="white", font=ImageFont.load_default(size=23))
    canvas.save(dest/"exchange.png")


def test_tilted_footprint():
    half = torch.tensor([[.03, .02, .0125]]).expand(3, -1)
    s = 2**-.5
    q = torch.tensor([[1., 0, 0, 0], [s, 0, 0, s], [s, s, 0, 0]])
    torch.testing.assert_close(footprint(q, half), torch.tensor([[.03, .02], [.02, .03], [.03, .0125]]))


@gpu
def test_machine_wall_contact_allows_supported_release():
    """Place an already carried sponge just against a center partition."""
    cfg = machine("lift.machine.stage=deposit")
    env = LiftEnv(cfg)
    env.reset()
    task = env.machine
    # Move the jaws clear before relocating the sponge from its reset lane.
    parked = pose(env.model, cfg, -cfg.lift.machine.pitch, .115, .82)
    desired, raw = env._pose_bank([parked]).expand(env.n, -1).chunk(2, 1)
    env.q[:, env.joints] = desired
    wp.to_torch(env.d.act).copy_(desired)
    wp.to_torch(env.d.ctrl).copy_(desired)
    env.drive.reset(desired, raw)
    # The reset sponge has its long edge across the lane. Start it with
    # 0.1 mm soft contact at both the floor and wall.
    env.xyz[:] = task.center
    env.xyz[:, 1] = task.bounds[1]-env.half[:, 0]+.0001
    env.xyz[:, 2] -= .0001
    task.pickup.fill_(True)
    task.carried.fill_(True)
    env.step(torch.zeros_like(env.actions))
    first = wp.to_torch(env.flag_buffer)[0]
    assert ((first & TRAY_CONTACT) != 0).all()
    assert ((first & FOREIGN_CONTACT) == 0).all()
    assert task.released.all()


@gpu
def test_set_down_progress():
    cfg = machine("lift.machine.reward.set_down=2")
    env = LiftEnv(cfg)
    env.reset()
    task, c = env.machine, cfg.lift.machine
    flags = torch.zeros((env.steps, env.n), device="cuda", dtype=torch.int32)
    env.actions.zero_()
    env.tick = 1
    env.xyz[:] = task.center
    env.ee[:] = task.center
    flags.fill_(ON_TRAY)
    task.step(env, flags)
    assert not (task.over_machine | task.on_machine | task.released).any()
    env.grasp.fill_(True)
    env.free.fill_(True)
    task.pickup.fill_(True)
    flags.fill_(FOREIGN_CONTACT)
    env.xyz[:, 2] += c.lift_height
    assert (task.step(env, flags) > 0).all()
    assert task.over_machine.all() and not task.on_machine.any()
    env.xyz[:] = task.center
    env.free.zero_()
    flags.fill_(ON_TRAY | FOREIGN_CONTACT)
    assert (task.step(env, flags) > 0).all()
    assert task.on_machine.all() and not task.released.any()
    flags.fill_(ON_TRAY)
    env.grasp.zero_()
    assert (task.step(env, flags) > 0).all()
    assert task.released.all() and not task.accepted.any()
    env.ee[:, 2] += c.withdraw
    assert (task.step(env, flags) > 0).all()
    assert not task.accepted.any()
    flags.fill_(ON_TRAY | FOREIGN_CONTACT)
    assert not task.step(env, flags).any()
    flags.fill_(ON_TRAY)
    assert not task.step(env, flags).any()
    assert not task.accepted.any()


@gpu
def test_machine_milestones_and_credit():
    """Inject support/contact histories to isolate reward and terminal edge cases."""
    cfg = machine("lift.machine.stage=rule")
    env = LiftEnv(cfg)
    task, c = env.machine, cfg.lift.machine
    flags = torch.full((env.steps, env.n), ON_TRAY, device="cuda", dtype=torch.int32)
    for stage in ("deposit", "deliver", "transfer", "rule"):
        task.schedule.stage = stage
        env.reset()
        if stage == "deliver":
            assert task.rehearsal.sum() == 1
            assert torch.equal(task.output, ~task.rehearsal)
            assert (env.xyz[task.output, 1].abs() <= c.jitter_xy).all()
            continue
        env.tick = 1
        env.xyz[:] = task.center
        env.ee[:] = task.center + c.withdraw
        for _ in range(c.settle_ticks):
            task.step(env, flags)
        assert not task.accepted.any()  # a push alone never qualifies
        env.grasp.fill_(True)
        env.free.fill_(True)
        env.xyz[:, 2] += c.lift_height
        task.step(env, flags)
        assert not task.pickup.any()  # a regrasp inside the machine is insufficient
        env.xyz[:] = task.center
        env.grasp.zero_()
        env.free.zero_()
        task.pickup.fill_(True)
        task.carried.fill_(True)
        flags.fill_(SUPPORT_CONTACT)  # Table contact alone is not tray support.
        task.step(env, flags)
        assert not task.released.any()
        flags.fill_(ON_TRAY)
        flags[0] |= FOREIGN_CONTACT
        task.step(env, flags)
        assert not env.streak.any()
        flags[0] = ON_TRAY
        env.ee[:] = task.center
        task.step(env, flags)
        assert not env.streak.any()
        env.ee[:] = task.center + c.withdraw
        for _ in range(c.settle_ticks-1):
            task.step(env, flags)
        assert not task.accepted.any()
        task.step(env, flags)
        assert task.accepted.all()
        if stage == "deposit":
            assert env.done.all() and env.success.all()
            assert not task.step(env, flags).any()
            continue
        assert (task.wait == c.delay_ticks[0]).all() and not env.done.any()
        assert not env.workspace.visible_pixels(env).any()
        assert not env.observe()[1][:, -8:].any()
        env.ee[:] = task.center
        for _ in range(c.delay_ticks[0]):
            task.step(env, flags)
        assert (task.wait == 1).all() and not task.output.any()
        env.ee[:] = task.center + c.withdraw
        task.step(env, flags)
        assert task.output.all() and not task.wait.any()
        assert not task.carried.any() and not task.second.any()
        torch.testing.assert_close(env.xyz, task.center.expand_as(env.xyz))
        assert not task.velocity.any()
        assert torch.equal(task.color, task.outgoing)
        for geom in env.workspace.layers:
            torch.testing.assert_close(env.desk.rgba[:, geom, :3], task.colors[task.outgoing])
        env.xyz[:, 1] = c.pitch  # put all eight in the left drawer
        env.ee[:] = task.center + 2*c.withdraw
        task.second.fill_(True)
        task.carried.fill_(True)
        for _ in range(c.settle_ticks):
            reward = task.step(env, flags)
        assert env.done.all() and task.placed.all()
        assert task.metrics()["destination_accuracy"] == .5
        if stage == "rule":
            assert torch.equal(env.success, task.target == 0)
            assert torch.equal(reward, (task.target == 0)*c.reward.delivery)
        else:
            assert env.success.all() and (reward == c.reward.delivery).all()
        assert not task.step(env, flags).any()


@gpu
def test_machine_ppo_and_paired_evaluation(tmp_path, request, monkeypatch):
    pytest.importorskip("torchrl")
    precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(precision))
    cfg = machine("lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=128",
                  "lift.updates=1", "lift.ppo.epochs=2", "lift.machine.stage=transfer",
                  "lift.machine.reward.set_down=2", "lift.machine.memory_weight=1",
                  "lift.machine.directed_carry=true")
    run = tmp_path/"machine"
    train(run, cfg)
    row = json.loads((run/"train.jsonl").read_text())
    assert row["stage"] == "transfer" and row["active_steps"] == 128
    assert np.isfinite(row["memory_loss"]) and row["memory_loss"] > 0
    assert row["first_pickup"] >= row["over_machine"] >= row["on_machine"]
    assert row["on_machine"] >= row["released_at_machine"] >= row["machine_deposit"]
    assert np.isfinite(row["loss"]) and row["rule_strength"] == 0.
    # Use a recognizable signal so a replay re-pooled from raw RGB would fail.
    prepare = Policy.prepare
    inputs = []

    def marked_frame(net, rgb):
        frame = 1 - prepare(net, rgb)
        inputs.append(frame)
        return frame

    monkeypatch.setattr(Policy, "prepare", marked_frame)
    evaluate(run, ["lift.machine.stage=rule"], "final.pt", lift="policy")
    path, = run.glob("eval_machine_final_*/metrics.json")
    score, = json.loads(path.read_text())["history"]
    assert score["stage"] == "rule" and score["rule_strength"] == 1.
    assert "reset/machine_deposit" in score
    ticks = cfg.lift.episode_ticks
    assert len(inputs) == 3*ticks  # live, memory-cleared and sampled
    with np.load(path.parent/"live.npz") as data:
        expected = (torch.stack(inputs[:ticks])*255).round().byte().cpu().numpy()
        np.testing.assert_array_equal(data["rgb"], expected[:, data["rows"]])
        assert data["color"].shape == (16, 8)
        assert sorted(data["case"]) == list(range(8))
