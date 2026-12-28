"""CPU physics, batched reset, supervision and success checks for the ten commands."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")
import warp as wp

from src.policy.settings import config
from src.sim.contacts import TRAY, TRAY_WALL
from src.sim.geometry import HANDLE_CONTACT, SWITCH_CONTACT
from src.sim.scene import lift_scene
from src.workbench.interactions import TRAVEL, detent, indicator
from src.workbench.sort import Sort


@pytest.fixture
def scene():
    cfg = config(["recipe=interactions", "lift.worlds=40", "lift.curriculum.enabled=true"])
    w = cfg.lift
    n = w.worlds
    model = lift_scene(w).compile()
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        q = torch.tensor(model.qpos0, dtype=torch.float32).repeat(n, 1)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(w=w, n=n, q=q, v=torch.zeros(n, model.nv), obj=obj,
                              half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m,
                              height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
                              sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int))
        env.sort = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        env.sort.reset(env)
        yield env


def test_isolation_and_mixed_starts(scene):
    task = scene.sort
    assert task.instructions.unique(dim=0).shape[0] == 10
    for level in (0., .5, 1.):
        task.layout_level = level
        task.reset(scene)
        assert torch.equal(task.show_brick, task.pair.brick[:, 0] < 1)
        assert torch.equal(task.show_sponge, task.pair.sponge[:, 0] < 1)
        for i, goal in enumerate(task.goals):
            mask = task.goal == i
            assert mask.sum() == 4
            assert task.pair.order[mask].sum() == 2
            for subject, visible in (("brick", task.show_brick), ("sponge", task.show_sponge)):
                assert visible[mask].float().mean() == (1 if goal.subject == subject else level)
    data = mujoco.MjData(scene.model)
    for q in scene.q:
        data.qpos[:] = q.numpy()
        data.qpos[scene.model.jnt_qposadr[scene.model.actuator_trnid[:, 0]]] = [0, -.8, .4, 1.58, 0, .68]
        mujoco.mj_forward(scene.model, data)
        assert all(scene.model.geom("floor").id in c.geom for c in data.contact)


def test_switch_and_drawer_require_contact_correct_endpoint_and_release(scene):
    task = scene.sort
    controls = task.controls
    drawer = controls.drawer
    flags = torch.zeros((2, scene.n), dtype=torch.int32)
    controls.z.copy_(controls.positive.float()*TRAVEL)
    drawer.position.copy_(controls.positive.float()*drawer.travel)
    for _ in range(task.c.settle_ticks):
        assert not controls.step(scene, flags, task)[1].any()
    flags[0] = torch.where(controls.switch, SWITCH_CONTACT, HANDLE_CONTACT)
    for _ in range(task.c.settle_ticks):
        assert not controls.step(scene, flags, task)[1].any()
    flags.zero_()
    controls.z.copy_((~controls.positive).float()*TRAVEL)
    for _ in range(task.c.settle_ticks):
        _, won = controls.step(scene, flags, task)
    assert torch.equal(won, controls.active & ~controls.switch)
    controls.z.copy_(controls.positive.float()*TRAVEL)
    for _ in range(task.c.settle_ticks):
        _, won = controls.step(scene, flags, task)
    assert torch.equal(won, controls.active)


def test_switch_light_detent_and_visible_masks(scene):
    c = scene.sort.controls
    q = wp.from_torch(scene.q)
    wp.launch(indicator, scene.n, inputs=[q, scene.m.geom_rgba, c.pos, c.light])
    green = wp.to_torch(scene.m.geom_rgba)[:, c.light, 1]
    assert torch.equal(green > .9, c.z == TRAVEL)
    c.z[:2] = torch.tensor([.01, .04])
    force = wp.zeros(scene.v.shape)
    wp.launch(detent, scene.n, inputs=[q, force, c.pos, c.dof, c.weight])
    applied = wp.to_torch(force)[:, c.dof]
    assert applied[0] < c.weight < applied[1]
    seg = torch.zeros((1, 64*64, 2), dtype=torch.int32)
    seg[..., 0] = scene.model.geom("paddle").id
    seg[:, :64, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
    masks = scene.sort.masks.labels(seg)
    assert masks[0, -1, 0, 0] == .25
    assert masks[:, :-1].sum() == 0


def test_reset_camera_bank_has_clear_starts(scene):
    from src.control.servo_target import ServoTargetLimiter
    from src.sim.reset import _arm_bank
    scene.cube_index = int(scene.model.joint("cube_joint").qposadr[0])
    scene.ee_id = scene.model.site("gripperframe").id
    scene.drive = SimpleNamespace(limiter=ServoTargetLimiter(scene.model, .1))
    scene.w.bank_size = 256
    poses, transforms = _arm_bank(scene, np.random.default_rng(241))
    assert len(poses) == scene.w.bank_size
    center = torch.tensor([scene.w.sort.object_x, 0., .014, 1.])
    local = (center @ transforms).view(-1, 3)
    assert (local[:, :2].abs().amax(1) < -local[:, 2]).any()


def test_device_wins_leave_placement_scores_untouched(scene):
    task = scene.sort
    c = task.controls
    scene.required = 10
    scene.actions = torch.zeros(scene.n, 6)
    scene.success = torch.zeros(scene.n, dtype=torch.bool)
    scene.free = scene.grasp = scene.touch = scene.success
    scene.streak = scene.overflow = torch.zeros(scene.n, dtype=torch.int)
    flags = torch.zeros(2, scene.n, dtype=torch.int)
    scene.substeps = lambda: (None, None, flags.bool())
    flags[0] = torch.where(c.switch, SWITCH_CONTACT, HANDLE_CONTACT)
    task.step(scene, flags)
    c.z.copy_(c.positive.float()*TRAVEL)
    c.drawer.position.copy_(c.positive.float()*c.drawer.travel)
    flags.zero_()
    for _ in range(task.c.settle_ticks):
        reward = task.step(scene, flags)
    assert torch.equal(scene.success, c.active)
    assert (reward[c.active] >= task.r.complete).all()
    assert not task.step(scene, flags)[c.active].any()
    row = task.metrics(scene)
    assert row["left_success"] == row["right_success"] == row["wrong_tray"] == 0
    assert row["drawer_close_success"] == row["switch_high_success"] == 1


def test_sparse_chain_advances_stages_without_intermediate_reward_or_command_change(tmp_path, monkeypatch):
    import json
    from src.policy import instruction
    from src.workbench.chains import CHAINS

    cfg = config(["recipe=chains_sparse", "lift.worlds=8", "lift.sort.chains=[switch_then_drawer]"])
    w = cfg.lift
    n = w.worlds
    torch.manual_seed(0)
    raw = {instruction.phrase(CHAINS["switch_then_drawer"]): torch.randn(384).tolist()}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)

    model = lift_scene(w).compile()
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        q = torch.tensor(model.qpos0, dtype=torch.float32).repeat(n, 1)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, limit=w.episode_ticks, q=q, v=torch.zeros(n, model.nv), obj=obj,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            required=w.hold_ticks * 10, actions=torch.zeros(n, 6),
            success=torch.zeros(n, dtype=torch.bool), tick=0,
            streak=torch.zeros(n, dtype=torch.int), overflow=torch.zeros(n, dtype=torch.int),
        )
        env.free = env.grasp = env.touch = torch.zeros(n, dtype=torch.bool)
        env.sort = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        env.sort.reset(env)
        task = env.sort
        c = task.controls
        initial_cmd = task.command.clone()
        flags = torch.zeros(2, n, dtype=torch.int)
        env.substeps = lambda: (None, None, flags.bool())

        # Complete stage 0 (switch_high): zero reward, command unchanged, done_target stays False.
        flags[0] = SWITCH_CONTACT
        task.step(env, flags)
        c.z.fill_(TRAVEL)
        flags.zero_()
        for _ in range(task.c.settle_ticks):
            assert not task.done_target(env).any()
            r0 = task.step(env, flags)
            assert (r0 == 0).all()
        assert (task.chain_stage == 1).all()
        assert not env.success.any()
        torch.testing.assert_close(task.command, initial_cmd)

        # Complete stage 1 (drawer_open): done_target turns True during settle, pays r.complete at finish.
        flags[0] = HANDLE_CONTACT
        task.step(env, flags)
        c.drawer.position.fill_(c.drawer.travel)
        flags.zero_()
        for step_idx in range(task.c.settle_ticks):
            r1 = task.step(env, flags)
            if step_idx < task.c.settle_ticks - 1:
                assert task.done_target(env).all()
                assert (r1 == 0).all()
            else:
                assert (r1 == task.r.complete).all()
        assert env.success.all() and task.done.all()
        assert task.physics_state().shape == (n, 18)


def test_mid_episode_prompt_switch_preserves_fixtures_and_updates_command(tmp_path, monkeypatch):
    import json
    from src.policy import instruction
    from src.workbench.sort import vocabulary

    cfg = config(["recipe=interactions_dense", "lift.worlds=20",
                  "lift.sort.switch_prob=1.0", "lift.sort.switch_pre_prob=1.0",
                  "lift.sort.switch_ticks=[2,2]"])
    w = cfg.lift
    n = w.worlds
    goals, _, _ = vocabulary(w.sort)
    torch.manual_seed(1)
    raw = {instruction.phrase(g): torch.randn(384).tolist() for g in goals}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)

    model = lift_scene(w).compile()
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        q = torch.tensor(model.qpos0, dtype=torch.float32).repeat(n, 1)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, limit=w.episode_ticks, q=q, v=torch.zeros(n, model.nv), obj=obj,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            required=w.hold_ticks * 10, actions=torch.zeros(n, 6),
            success=torch.zeros(n, dtype=torch.bool), tick=0,
            streak=torch.zeros(n, dtype=torch.int), overflow=torch.zeros(n, dtype=torch.int),
        )
        env.free = env.grasp = env.touch = torch.zeros(n, dtype=torch.bool)
        env.sort = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        env.sort.reset(env)
        task = env.sort
        before_goal = task.goal.clone()
        before_cmd = task.command.clone()
        before_drawer = task.controls.drawer.position.clone()
        before_switch = task.controls.z.clone()
        flags = torch.zeros(2, n, dtype=torch.int)
        env.substeps = lambda: (None, None, flags.bool())
        env.tick = 1
        task.step(env, flags)
        assert not task.switched.any()
        env.tick = 2
        task.step(env, flags)
        assert task.switched.all()
        assert (task.goal != before_goal).all()
        assert not torch.allclose(task.command, before_cmd)
        # Mid-episode switch must never teleport physical fixtures.
        torch.testing.assert_close(task.controls.drawer.position, before_drawer)
        torch.testing.assert_close(task.controls.z, before_switch)
