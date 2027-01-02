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
        assert torch.equal(task.pair.active[:, 1], task.pair.brick[:, 0] < 1)
        assert torch.equal(task.pair.active[:, 0], task.pair.sponge[:, 0] < 1)
        for i, goal in enumerate(task.goals):
            mask = task.goal == i
            assert mask.sum() == 4
            assert task.pair.order[mask].sum() == 2
            for subject, visible in zip(task.pair.names, task.pair.active.T, strict=True):
                assert visible[mask].float().mean() == (1 if goal.subject == subject else level)
    data = mujoco.MjData(scene.model)
    for q in scene.q:
        data.qpos[:] = q.numpy()
        data.qpos[scene.model.jnt_qposadr[scene.model.actuator_trnid[:, 0]]] = [0, -.8, .4, 1.58, 0, .68]
        mujoco.mj_forward(scene.model, data)
        assert all(scene.model.geom("floor").id in c.geom for c in data.contact)


def test_task_success_pools_starts_across_objects_and_sides_before_handoffs(scene):
    task = scene.sort
    # Unequal sampling. Six sponge-left starts win, ten other placements miss.
    requests = ["sponge_left"]*6 + ["sponge_right"]*2 + ["brick_left"]*4 + ["brick_right"]*4
    requests += ["sponge_hold", "brick_hold", "drawer_open", "drawer_close", "switch_high", "switch_low"]*4
    task.initial_goal = torch.tensor([task.names.index(name) for name in requests])
    task.goal = task.initial_goal.clone()
    task.goal[:6] = task.names.index("drawer_open")
    task.switched[:6] = True
    task.switch_prob = .25
    task._sync_active(scene, task.goal, move_fixtures=False)
    scene.overflow = torch.zeros(scene.n, dtype=torch.int)
    scene.success = torch.tensor([name in ("sponge_left", "brick_hold", "switch_low")
                                  for name in requests])
    row = task.metrics(scene)
    assert row["task_success_place"] == 6/16
    assert row["task_success_hold"] == .5
    assert row["task_success_drawer"] == 0
    assert row["task_success_switch"] == .5 and row["switch_success"] == 1
    assert row["sponge_left_success"] == 1 and row["left_success"] == 0
    assert "task_success_drop" not in row and "task_success_touch" not in row


def test_switch_and_drawer_require_endpoint_and_settle_without_release(scene):
    task = scene.sort
    controls = task.controls
    drawer = controls.drawer
    flags = torch.zeros((2, scene.n), dtype=torch.int32)
    # Starting at the opposite half, reaching the target endpoint and settling wins
    # even while still in contact and without handle-only contact.
    flags[0] = torch.where(controls.switch, SWITCH_CONTACT, HANDLE_CONTACT)
    drawer.position.copy_(controls.positive.float()*drawer.travel)
    controls.z.copy_((~controls.positive).float()*TRAVEL)
    for _ in range(task.c.settle_ticks):
        _, won = controls.step(scene, flags, task)
    assert torch.equal(won, controls.active & ~controls.switch)
    flags.zero_()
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
    seg32 = torch.zeros((1, 32*32, 2), dtype=torch.int32)
    seg32[..., 0] = scene.model.geom("paddle").id
    seg32[:, :32, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
    masks32 = scene.sort.masks.labels(seg32)
    assert masks32.shape == (1, masks.shape[1], 16, 16)
    assert masks32[0, -1, 0, 0] == .5
    assert masks32[:, :-1].sum() == 0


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
    raw = {text: torch.randn(384).tolist()
           for text in instruction.phrasings(CHAINS["switch_then_drawer"])}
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
        env.actions.fill_(.75)  # even effort must be absent from sparse extrinsic reward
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
        row = task.metrics(env)
        assert row["task_success_chain"] == 1 and "task_success_drawer" not in row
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
    raw = {text: torch.randn(384).tolist() for g in goals for text in instruction.phrasings(g)}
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


def prepare(env):
    env.required = env.w.hold_ticks*2
    env.actions = torch.zeros(env.n, 6)
    env.success = torch.zeros(env.n, dtype=torch.bool)
    env.grasp = env.free = env.touch = torch.zeros_like(env.success)
    env.streak = torch.zeros(env.n, dtype=torch.int)
    env.tick = 1
    high = torch.zeros(2, env.n, dtype=torch.bool)
    env.substeps = lambda: (None, torch.zeros_like(high), high)
    return torch.zeros_like(high, dtype=torch.int), high


def test_no_rnd_signal_from_changing_only_the_target_or_judge(scene):
    from src.sim.env import LiftEnv
    task = scene.sort
    scene.origin = torch.zeros(6)
    scene.drawer = scene.machine = None
    scene.joints = scene.dof = torch.arange(6)
    task.layout_level = 1.
    task.reset(scene)
    before = LiftEnv.physics_state(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["brick_left"]))
    task.best.fill_(10.)
    task.supported.fill_(True)
    task.rest.fill_(2)
    task.controls.touched.fill_(True)
    task.pair.brick[:, 3:].neg_()
    torch.testing.assert_close(LiftEnv.physics_state(scene), before, rtol=0, atol=0)
    task.pair.sponge[:, 0] += .01
    assert not torch.equal(before, LiftEnv.physics_state(scene))


def test_wrong_tray_never_labels_done_and_switch_discards_settle(scene):
    from src.sim.geometry import TRAY_CONTACT
    task = scene.sort
    flags, _ = prepare(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["sponge_left"]))
    task.switch_prob = 1.
    task.switch_pending[0] = True
    task.switch_at[0] = 2
    task.next_goal[0] = task.atomic_index["sponge_right"]
    scene.xyz[:, 0] = task.c.center_x
    scene.xyz[:, 1] = -task.c.pitch
    scene.xyz[0, 1] = task.c.pitch
    scene.xyz[:, 2] = task.c.base_height + scene.half[:, 2]
    task.pair.sponge[:, :3].copy_(scene.xyz)
    flags.fill_(TRAY_CONTACT)
    task.step(scene, flags)
    assert task.done_target(scene).nonzero().flatten().tolist() == [0]
    scene.tick = 2
    task.step(scene, flags)
    assert not task.done_target(scene).any()
    assert task.switched[0] and not task.supported[0] and task.rest[0] == 0
    for _ in range(task.c.settle_ticks):
        task.step(scene, flags)
    assert task.wrong[1:].all() and not task.done_target(scene).any()


def test_loaded_switch_preserves_pose_but_not_streak_or_future_wrong_pickups(scene):
    task = scene.sort
    flags, high = prepare(scene)
    task.layout_level = 1.
    task.reset(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["sponge_hold"]))
    task.switch_prob = 1.
    task.switch_pending.fill_(True)
    task.switch_at.fill_(2)
    task.next_goal.fill_(task.atomic_index["brick_hold"])
    task.pair.sponge[:, 2] = .12
    task.pair.refresh(scene)
    high.fill_(True)
    task.step(scene, flags)
    assert task.done_target(scene).all()
    scene.tick = 2
    task.step(scene, flags)
    assert task.switched.all() and not task.done_target(scene).any()
    assert (task.pair.sponge[:, 2] == .12).all()
    high.zero_()
    task.step(scene, flags)
    assert not task.wrong_object.any()
    for z in (.0125, .12):
        task.pair.sponge[:, 2] = z
        task.pair.refresh(scene)
        task.step(scene, flags)
    assert task.wrong_object.all()


def test_live_fixture_endpoint_and_repeat_command_at_switch(scene):
    task = scene.sort
    flags, _ = prepare(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["drawer_open"]))
    task.switch_prob = 1.
    task.switch_pending.fill_(True)
    task.switch_at.fill_(1)
    task.controls.z.fill_(TRAVEL)
    task.next_goal.fill_(task.atomic_index["switch_high"])
    task.next_goal[0] = task.atomic_index["drawer_close"]
    task.step(scene, flags)
    assert (task.goal == task.atomic_index["switch_low"]).all()
    assert not task.controls.touched.any() and not task.done_target(scene).any()
    assert (task.controls.z == TRAVEL).all()


def test_tabletop_verified_bank_binding_masks_and_tap(tmp_path, monkeypatch):
    import json
    from src.policy import instruction
    from src.workbench.sort import vocabulary
    from src.workbench.world import half_size, visible_geoms
    cfg = config(["recipe=tabletop", "lift.worlds=108"])
    w, n = cfg.lift, cfg.lift.worlds
    goals, _, _ = vocabulary(w.sort)
    raw = {text: torch.randn(384).tolist() for g in goals for text in instruction.phrasings(g)}
    (tmp_path/"bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)
    model = lift_scene(w).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        d = mjw.make_data(model, nworld=n, nconmax=48, njmax=768)
        q = wp.to_torch(d.qpos)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(w=w, n=n, limit=w.episode_ticks, q=q, v=wp.to_torch(d.qvel), obj=obj,
                              steps=cfg.lift_env.n_substeps, required=w.hold_ticks*cfg.lift_env.n_substeps,
                              half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m, d=d,
                              height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
                              sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int))
        jaw = np.full(model.ngeom, -1, np.int32)
        env.sort = task = Sort(env, jaw, TRAY, TRAY_WALL)
        task.reset(env)
        assert task.instructions.shape == (28, 10, 384)
        assert set(task.goal.tolist()) == set(task.allowed)
        assert task.atomic_index["eraser_right"] not in task.next_goal
        env.success = task.tap.clone()
        env.overflow = torch.zeros(n, dtype=torch.int)
        row = task.metrics(env)
        assert row["task_success_touch"] == 1 and row["task_success_place"] == 0
        assert "eraser_right_success" not in row
        assert torch.equal(task.pair.sponge[:, 0] > .21, task.pair.order.bool())
        mjw.fwd_kinematics(m, d)
        for side, tray in enumerate(("teal_tray", "orange_tray")):
            torch.testing.assert_close(wp.to_torch(d.xpos)[:, model.body(tray).id, :2], task.centers[:, side])
        for name in ("pull_bar", "paddle"):
            geom = model.geom(name)
            y = wp.to_torch(d.geom_xpos)[:, geom.id, 1]
            expected = model.body(geom.bodyid[0]).pos[1] + task.controls.mount[:, 1]
            torch.testing.assert_close(y, expected)
        active = task.pair.active
        assert set(active.sum(1).tolist()) == {3, 4}
        assert (task.pair.midpoint[:, 0] < .27).all()
        for goals in (task.goal, task.next_goal):
            assert active[task.pair.rows, task.objects[goals]].all()
        for i, pose in enumerate(task.pair.poses):
            assert torch.equal(pose[:, 0] < 1., active[:, i])
        for channel, name in zip((0, 1, 6, 7, 8, 9), instruction.TABLETOP, strict=True):
            tag = task.pair.ids[task.pair.names.index(name)]
            task.instruct(env, torch.full_like(task.goal, task.atomic_index[name+"_touch"]))
            assert (wp.to_torch(env.targets) == tag).all()
            classes = task.masks.classes[list(visible_geoms(model, name))]
            assert (classes == torch.nn.functional.one_hot(torch.tensor(channel), 10)).all()
        eraser = task.pair.poses[task.pair.names.index("eraser")]
        eraser[:, 2] = .12
        task.next_goal.fill_(task.atomic_index["eraser_touch"])
        task.instruct(env, torch.full_like(task.goal, task.atomic_index["eraser_hold"]))
        assert task.drawer_goals[task._handoff()].all()
        eraser[:, 2] = half_size(model, "eraser")[2]
        task.instruct(env, torch.full_like(task.goal, task.atomic_index["eraser_touch"]))
        flags, _ = prepare(env)
        task.switch_pending.zero_()
        flags[0] = 1
        env.xyz[0, 0] += .03
        grip = torch.zeros_like(flags, dtype=torch.bool)
        grip[0, 1] = True
        env.substeps = lambda: (None, grip, torch.zeros_like(grip))
        task.step(env, flags)
        assert not task.done_target(env).any()
        flags.zero_()
        for _ in range(task.c.settle_ticks):
            task.step(env, flags)
        assert task.bad_tap[:2].all() and not env.success[:2].any() and env.success[2:].all()


def test_late_tap_does_not_complete_preactuated_fixture(scene):
    task = scene.sort
    flags, _ = prepare(scene)
    task.controls.drawer.position.fill_(task.controls.drawer.travel)
    active = torch.full_like(task.goal, task.atomic_index["drawer_open"])
    task._sync_active(scene, active, move_fixtures=False)
    flags.fill_(HANDLE_CONTACT)
    task.step(scene, flags)
    flags.zero_()
    for _ in range(task.c.settle_ticks):
        task.step(scene, flags)
    assert not task.controls.touched.any()
    assert not task.done_target(scene).any()


def test_post_success_handoff_keeps_loaded_grip_and_resets_advisory_label(scene):
    task = scene.sort
    flags, high = prepare(scene)
    task.layout_level = 1.
    task.reset(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["sponge_hold"]))
    task.switch_prob = 1.
    task.switch_pending.fill_(True)
    task.next_goal.fill_(task.atomic_index["sponge_left"])
    task.pair.sponge[:, 2] = .12
    task.pair.refresh(scene)
    high.fill_(True)
    scene.streak.fill_(scene.required-2)
    scene.free = scene.grasp = torch.ones_like(scene.success)
    before = scene.q.clone()
    reward = task.step(scene, flags)
    assert task.post_switched.all() and (reward >= task.r.complete).all()
    assert not task.done_target(scene).any() and not task.done.any()
    assert scene.grasp.all() and torch.equal(before, scene.q)


def test_adaptive_sampling_reallocates_pairs_preserves_balance_and_ignores_audit():
    cfg = config([
        "recipe=interactions", "lift.worlds=160", "lift.curriculum.enabled=true",
        "lift.sort.adaptive_sampling=true", "lift.sort.adaptive_min_share=0.25",
        "lift.sort.adaptive_window=4",
    ])
    w, n = cfg.lift, cfg.lift.worlds
    model = lift_scene(w).compile()
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        q = torch.tensor(model.qpos0, dtype=torch.float32).repeat(n, 1)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, q=q, v=torch.zeros(n, model.nv), obj=obj,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            success=torch.zeros(n, dtype=torch.bool), overflow=torch.zeros(n, dtype=torch.int),
        )
        task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        task.layout_level = 1.
        # Before any observations, allocation is strictly uniform (8 pairs = 16 worlds per goal).
        task.reset(env)
        assert (task.pair_counts == 8).all()
        for i in task.allowed:
            mask = task.goal == i
            assert mask.sum() == 16
            assert task.pair.order[mask].sum() == 8

        # Master the 4 fixture goals while leaving the 6 object goals at 0%.
        fixtures = {task.atomic_index[k] for k in ("drawer_open", "drawer_close", "switch_high", "switch_low")}
        is_fixture = torch.tensor([int(g) in fixtures for g in task.goal])
        env.success = is_fixture.clone()
        # Even if switched episodes into fixtures fail, clean unswitched starts keep fixture SR = 1.0.
        first_fixture = is_fixture.nonzero()[0, 0]
        task.switched[first_fixture] = True
        env.success[first_fixture] = False
        task.observe(env)

        # Next reset drops mastered fixtures to the floor (min_pairs = 2 -> 4 worlds each)
        # and shifts the remaining 72 pairs across the 6 failing object goals (12 pairs = 24 worlds each).
        task.layout_level = 0.5
        task.reset(env)
        assert int(task.pair_counts.sum()) == n // 2
        for idx, goal_id in enumerate(task.allowed):
            mask = task.goal == goal_id
            expected_pairs = 2 if goal_id in fixtures else 12
            assert int(task.pair_counts[idx]) == expected_pairs
            assert int(mask.sum()) == 2 * expected_pairs
            # Exact 50/50 near/far slot balance preserved for every goal.
            assert int(task.pair.order[mask].sum()) == expected_pairs

        # Unweighted mean_goal_success and share bounds are reported in metrics().
        env.success = torch.tensor([int(g) in fixtures for g in task.goal])
        row = task.metrics(env)
        assert row["mean_goal_success"].item() == pytest.approx(0.4)
        assert row["adaptive_min_share"].item() == pytest.approx(2 / 80)
        assert row["adaptive_max_share"].item() == pytest.approx(12 / 80)

        # When every goal reaches 100% SR across the rolling window, allocation returns to uniform.
        for _ in range(task.adaptive_window):
            env.success = torch.ones(n, dtype=torch.bool)
            task.observe(env)
        task.reset(env)
        assert (task.pair_counts == 8).all()

        # Audit mode always stays uniform and ignores observe().
        env.audit = True
        env.success = torch.zeros(n, dtype=torch.bool)
        task.observe(env)
        task.reset(env)
        for i in task.allowed:
            assert (task.goal == i).sum() == 16


def test_adaptive_sampling_rejects_invalid_settings(scene):
    for override in ("lift.sort.adaptive_min_share=0.0", "lift.sort.adaptive_min_share=1.5",
                     "lift.sort.adaptive_window=0"):
        cfg = config(["recipe=interactions", "lift.worlds=40", "lift.sort.adaptive_sampling=true", override])
        scene.w = cfg.lift
        with pytest.raises(ValueError, match="adaptive_min_share"):
            Sort(scene, np.full(scene.model.ngeom, -1, np.int32), TRAY, TRAY_WALL)


def test_loaded_drop_adds_object_agnostic_drop_tasks_without_carry_reward():
    from src.control.servo_target import ServoTargetLimiter
    from src.policy.instruction import phrasings

    cfg = config(["recipe=interactions", "lift.worlds=48", "lift.sort.loaded_drop=true"])
    w, n = cfg.lift, cfg.lift.worlds
    model = lift_scene(w).compile()
    joints = torch.tensor([int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)])
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        q = torch.tensor(model.qpos0, dtype=torch.float32).repeat(n, 1)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        rendered = [0]
        env = SimpleNamespace(
            w=w, n=n, q=q, v=torch.zeros(n, model.nv), obj=obj, joints=joints,
            ee_id=model.site("gripperframe").id,
            drive=SimpleNamespace(limiter=ServoTargetLimiter(model, cfg.lift_env.action_scale)),
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            overflow=torch.zeros(n, dtype=torch.int),
            render=lambda: rendered.__setitem__(0, rendered[0] + 1),
        )
        task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        assert len(task.goals) == 12
        assert task.names[-2:] == ["drop_left", "drop_right"]
        assert task.instructions.unique(dim=0).shape[0] == 12
        for g in task.goals[-2:]:
            assert len(phrasings(g)) == 12
        task.reset(env)
        assert task.loaded_bank is not None
        lp = task.loaded_place
        # Exactly the 2 drop goals (4 worlds each = 8 worlds) start gripped, 50/50 sponge & brick.
        assert int(lp.sum()) == 8
        assert torch.equal(lp, task.drop_goals[task.goal])
        assert int((task.drop_object[lp] == 0).sum()) == 4
        assert int((task.drop_object[lp] == 1).sum()) == 4
        # Loaded bank spans both sides of the tabletop, independent of target tray side.
        ys = task.loaded_bank.obj_pose[:, :, 1]
        assert (ys > 0.05).any() and (ys < -0.05).any()
        base_q = torch.zeros(n, model.nu)
        base_raw = torch.zeros(n, model.nu)
        q_out, raw_out = task.apply_loaded(env, base_q, base_raw)
        assert rendered[0] == 1
        assert (q_out[lp, 5] < 0).all()
        assert (q_out[~lp] == 0).all()
        assert (raw_out[lp] != 0).any()
        assert (env.xyz[lp, 2] > task.c.base_height + task.c.rim + 0.02).all()
        # Hovering gripped over the tray earns zero reach/grasp/lift/carry shaping.
        flags, _ = prepare(env)
        env.grasp = lp.clone()
        env.free = lp.clone()
        env.touch = lp.clone()
        env.ee[lp] = env.xyz[lp]
        reward = task.step(env, flags)
        assert (reward[lp] == 0).all()
        env.success = lp & (task.side == 0)
        row = task.metrics(env)
        assert row["task_success_drop"] == .5 and row["task_success_place"] == 0
        assert "drop_left_success" in row and "drop_right_success" in row
        assert "drop_left_touch" not in row

        # In audit mode, default reset keeps floor starts; explicit force=True loads drop trials.
        env.audit = True
        audit_task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        audit_task.reset(env)
        q_floor, _ = audit_task.apply_loaded(env, base_q, base_raw)
        assert (q_floor == 0).all()
        audit_task.instruct(env, torch.full_like(audit_task.goal, audit_task.atomic_index["drop_left"]))
        q_drop, _ = audit_task.apply_loaded(env, base_q, base_raw, force=True)
        assert (q_drop[:, 5] < 0).all()


def test_sort_carry_3d_rewards_approaching_and_lowering_into_requested_tray(scene):
    from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT

    task = scene.sort
    flags, _ = prepare(scene)
    task.layout_level = 1.  # Ensure the sponge is on the desk before overriding the goal.
    task.reset(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["sponge_left"]))

    # Start gripped over the requested tray at high z (world 0), wrong tray (world 1),
    # and pushed on the floor (world 2, never carried).
    scene.xyz[:, 0] = task.c.center_x
    scene.xyz[:, 1] = task.c.pitch
    scene.xyz[1, 1] = -task.c.pitch  # wrong tray: d3 >= 2 * pitch -> 0 carry
    scene.xyz[:, 2] = 0.14
    scene.ee.copy_(scene.xyz)
    scene.grasp = torch.ones_like(scene.success)
    scene.free = torch.ones_like(scene.success)
    scene.touch = torch.ones_like(scene.success)
    scene.grasp[2] = False
    scene.free[2] = False
    r_high = task.step(scene, flags)
    assert r_high[0] > r_high[1] and r_high[0] > r_high[2]

    # Hovering higher over the tray earns zero extra reward; lowering toward tray_z pays smoothly.
    scene.xyz[:, 2] = 0.20
    scene.ee.copy_(scene.xyz)
    assert (task.step(scene, flags) == 0).all()

    scene.xyz[:, 2] = 0.06
    scene.ee.copy_(scene.xyz)
    r_low = task.step(scene, flags)
    assert r_low[0] > 0 and r_low[1] == 0 and r_low[2] == 0

    # Moving away and returning to the same height cannot farm reward (running max).
    scene.xyz[:, 2] = 0.14
    scene.ee.copy_(scene.xyz)
    assert (task.step(scene, flags) == 0).all()
    scene.xyz[:, 2] = 0.06
    scene.ee.copy_(scene.xyz)
    assert (task.step(scene, flags) == 0).all()

    # Reaching the tray floor while still supported (jaws touching) pays remaining 3D carry credit.
    tray_z = task.c.base_height + scene.half[:, 2]
    scene.xyz[:, 2] = tray_z
    scene.ee.copy_(scene.xyz)
    scene.free.zero_()
    flags.fill_(TRAY_CONTACT | FOREIGN_CONTACT)
    r_touch_base = task.step(scene, flags)
    assert task.supported[0] and not task.released[0]
    assert r_touch_base[0] > 0 and r_touch_base[1] == 0

    # Clean release (no jaw contact) pays r.release and settles WITHOUT withdrawing the gripper
    # or requiring prior carry (world 2 also wins once stationary on the tray base).
    scene.grasp.zero_()
    flags.fill_(TRAY_CONTACT)
    r_release = task.step(scene, flags)
    assert task.released[0] and task.released[2]
    assert r_release[0] == pytest.approx(task.r.release, abs=1e-5)

    for _ in range(task.c.settle_ticks - 1):
        task.step(scene, flags)
    assert scene.success[0] and scene.success[2] and task.wrong[1]

    # Re-grasping or hovering again after completion earns zero.
    flags.fill_(TRAY_CONTACT | FOREIGN_CONTACT)
    assert task.step(scene, flags)[0] == 0
    flags.fill_(TRAY_CONTACT)
    assert task.step(scene, flags)[0] == 0

    # Mid-air free-fall (not gripped, not supported) earns zero carry credit.
    task.reset(scene)
    task.instruct(scene, torch.full_like(task.goal, task.atomic_index["sponge_left"]))
    scene.xyz[:, 0] = task.c.center_x
    scene.xyz[:, 1] = task.c.pitch
    scene.xyz[:, 2] = 0.14
    scene.ee.copy_(scene.xyz)
    scene.grasp.fill_(True)
    scene.free.fill_(True)
    scene.touch.fill_(True)
    flags.zero_()
    task.step(scene, flags)
    scene.grasp.zero_()
    scene.free.zero_()
    scene.xyz[:, 2] = 0.05
    assert (task.step(scene, flags) == 0).all()


def test_per_goal_mix_curriculum_gates_fixtures_on_success_and_objects_on_lift(scene):
    from src.training.curriculum import GoalCurriculum

    task = scene.sort
    keys = dict(task.mix_gate_keys)
    assert keys["sponge_hold"] == "sponge_hold_lift"
    assert keys["sponge_left"] == "sponge_left_lift"
    assert keys["brick_right"] == "brick_right_lift"
    assert keys["drawer_open"] == "drawer_open_success"
    assert keys["switch_high"] == "switch_high_success"

    w = config([
        "recipe=interactions",
        "lift.curriculum.enabled=true",
        "lift.curriculum.threshold=0.70",
        "lift.curriculum.window_updates=2",
        "lift.curriculum.ramp_updates=4",
    ]).lift
    gc = GoalCurriculum(w, task.mix_gate_keys)
    assert gc.levels(1, fallback=0.0) == [0.0] * len(task.allowed)

    # Drawer passes while sponge_left lags; only drawer ramps until fallback kicks in.
    row = {k: 0.2 for _, k in task.mix_gate_keys}
    row["drawer_open_success"] = 0.8
    assert gc.observe(1, row) == []
    promoted = gc.observe(2, row)
    assert [name for name, _ in promoted] == ["drawer_open"]
    assert gc.passed_count == 1
    levels = dict(zip([n for n, _ in task.mix_gate_keys], gc.levels(4, fallback=0.0), strict=True))
    assert levels["drawer_open"] == pytest.approx(0.5)
    assert levels["sponge_left"] == 0.0

    # Fallback floor lifts laggard goals cleanly without lowering promoted ones.
    levels_fb = dict(zip([n for n, _ in task.mix_gate_keys], gc.levels(6, fallback=0.4), strict=True))
    assert levels_fb["drawer_open"] == pytest.approx(1.0)
    assert levels_fb["sponge_left"] == pytest.approx(0.4)

    # Sort.reset() honors per-goal goal_mix_levels (only promoted goals show distractors).
    task.switch_prob = 0.0
    per_goal = torch.zeros(len(task.allowed))
    per_goal[task.allowed.index(task.atomic_index["drawer_open"])] = 1.0
    task.goal_mix_levels = per_goal
    task.reset(scene)
    d_open = task.goal == task.atomic_index["drawer_open"]
    sp_left = task.goal == task.atomic_index["sponge_left"]
    assert task.pair.active[d_open].all()
    assert task.pair.active[sp_left, 0].all() and not task.pair.active[sp_left, 1].any()
    task.goal_mix_levels = None


def test_configurable_workbench_subset_with_loaded_drop_and_no_touch(tmp_path, monkeypatch):
    import json
    from src.control.servo_target import ServoTargetLimiter
    from src.policy import instruction
    from src.workbench.sort import vocabulary
    from src.workbench.world import visible_geoms

    cfg = config([
        "recipe=tabletop",
        "lift.worlds=72",  # 18 goals * 4 worlds
        "lift.sort.objects=[sponge,brick,charger,eraser]",
        "lift.sort.touch=false",
        "lift.sort.loaded_drop=true",
        "lift.sort.holdout=null",
    ])
    w, n = cfg.lift, cfg.lift.worlds
    goals, names, allowed = vocabulary(w.sort)
    assert len(goals) == len(allowed) == 18
    raw = {text: torch.randn(384).tolist() for g in goals for text in instruction.phrasings(g)}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)

    model = lift_scene(w).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pad") == -1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "carton") == -1
    joints = torch.tensor([int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)])
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        d = mjw.make_data(model, nworld=n, nconmax=48, njmax=768)
        q = wp.to_torch(d.qpos)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, limit=w.episode_ticks, q=q, v=wp.to_torch(d.qvel), obj=obj, joints=joints,
            ee_id=model.site("gripperframe").id,
            drive=SimpleNamespace(limiter=ServoTargetLimiter(model, cfg.lift_env.action_scale)),
            steps=cfg.lift_env.n_substeps, required=w.hold_ticks * cfg.lift_env.n_substeps,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m, d=d,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            render=lambda: None,
        )
        task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        task.reset(env)
        assert not task.has_touch
        assert task.pair.names == ("sponge", "brick", "charger", "eraser")
        assert len(task.pair.layouts) == 6
        assert task.masks.classes.shape[1] == 8
        for channel, name in zip((0, 1, 6, 7), task.pair.names, strict=True):
            classes = task.masks.classes[list(visible_geoms(model, name))]
            assert (classes == torch.nn.functional.one_hot(torch.tensor(channel), 8)).all()
        lp = task.loaded_place
        assert int(lp.sum()) == 8
        # Drop objects must always be active on their partial desk.
        assert task.pair.active[lp, task.drop_object[lp]].all()
        q_out, raw_out = task.apply_loaded(env, torch.zeros(n, model.nu), torch.zeros(n, model.nu))
        assert (q_out[lp, 5] < 0).all() and (raw_out[lp] != 0).any()


def test_stack_and_loaded_stack_sampling_reward_anti_cheat_and_eval(tmp_path, monkeypatch):
    import json
    import math
    from src.control.servo_target import ServoTargetLimiter
    from src.policy import instruction
    from src.sim.geometry import FOREIGN_CONTACT, SUPPORT_CONTACT, TRAY_CONTACT
    from src.workbench.sort import vocabulary

    cfg = config([
        "recipe=tabletop",
        "lift.worlds=80",  # deliberately not divisible by 2 * num_goals
        "lift.sort.stack=true",
        "lift.sort.loaded_stack=true",
        "lift.sort.holdout=null",
    ])
    w, n = cfg.lift, cfg.lift.worlds
    goals, _, _ = vocabulary(w.sort)
    raw = {text: torch.randn(384).tolist() for g in goals for text in instruction.phrasings(g)}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)

    model = lift_scene(w).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    joints = torch.tensor([int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)])
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        d = mjw.make_data(model, nworld=n, nconmax=48, njmax=768)
        q = wp.to_torch(d.qpos)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, limit=w.episode_ticks, q=q, v=wp.to_torch(d.qvel), obj=obj, joints=joints,
            ee_id=model.site("gripperframe").id,
            drive=SimpleNamespace(limiter=ServoTargetLimiter(model, cfg.lift_env.action_scale)),
            steps=cfg.lift_env.n_substeps, required=w.hold_ticks * cfg.lift_env.n_substeps,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m, d=d,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            support_targets=wp.full(n, -1, dtype=int),
            overflow=torch.zeros(n, dtype=torch.int),
            render=lambda: None,
        )
        task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        task.reset(env)

        # Every stack world has both A and B active, and every loaded_stack has B active with A != B.
        is_on = task.stack_goals[task.goal]
        is_sd = task.stack_drop_goals[task.goal]
        assert int(is_on.sum()) == 20 and int(is_sd.sum()) == 12
        rows = task.pair.rows
        assert task.pair.active[rows[is_on], task.objects[task.goal][is_on]].all()
        assert task.pair.active[rows[is_on], task.stack_bases[task.goal][is_on]].all()
        assert task.pair.active[rows[is_sd], task.stack_bases[task.goal][is_sd]].all()
        assert task.pair.active[rows[is_sd], task.drop_object[is_sd]].all()
        assert (task.drop_object[is_sd] != task.stack_bases[task.goal][is_sd]).all()
        # support_targets matches B on stack worlds and -1 elsewhere.
        st = wp.to_torch(env.support_targets)
        assert torch.equal(st[task.stack], task.pair.geom_ids[task.base_idx[task.stack]])
        assert (st[~task.stack] == -1).all()
        # Critic privileged state includes 3D target & relative offset (4 + 5 controls + 7 stack = 16).
        assert task.privileged().shape == (n, 16)

        # Apply loaded starts for loaded_stack worlds: pre-credited, hovering earns 0.
        q_out, raw_out = task.apply_loaded(env, torch.zeros(n, model.nu), torch.zeros(n, model.nu))
        assert (q_out[is_sd, 5] < 0).all() and (raw_out[is_sd] != 0).any()
        flags, _ = prepare(env)
        env.grasp = is_sd.clone()
        env.free = is_sd.clone()
        env.touch = is_sd.clone()
        env.ee[is_sd] = env.xyz[is_sd]
        assert (task.step(env, flags)[is_sd] == 0).all()

        # Test hover-carry, release, settle and anti-cheat on brick_on_sponge across worlds 0..4.
        task.reset(env)
        task.switch_pending.zero_()
        stack_id = task.atomic_index["brick_on_sponge"]
        task.initial_goal.fill_(stack_id)
        task.instruct(env, torch.full_like(task.goal, stack_id))
        flags, _ = prepare(env)
        # Place sponge (base) at (.20, .00) rotated 45 deg; brick (subject) starts away at (.12, -.08).
        ang = math.pi / 8  # half of 45 deg
        sponge_z = float(task.pair.sizes[0, 0, 2])
        brick_z = float(task.pair.sizes[0, 1, 2])
        task.pair.poses[0][:, :3] = torch.tensor([.20, .00, sponge_z])
        task.pair.poses[0][:, 3:] = torch.tensor([math.cos(ang), 0., 0., math.sin(ang)])
        task.pair.poses[1][:, :3] = torch.tensor([.12, -.08, brick_z])
        task.pair.refresh(env)
        task.start_dist = task._target_dist(env)
        task.best.zero_()

        # World 0: lifts and carries cleanly to hover_pos above sponge.
        # World 1: beside sponge on floor (leaning) -> cannot win.
        # World 2: centered on sponge, jaws still touching (FOREIGN_CONTACT) -> cannot settle.
        # World 3: centered on sponge, but sponge is moving -> cannot settle.
        # World 4: centered on sponge with 45-deg rotated footprint check -> outside narrow local Y.
        place_z = sponge_z * 2 + brick_z
        hover_z = place_z + task.stack_hover_m
        env.grasp.fill_(True)
        env.free.fill_(True)
        env.touch.fill_(True)
        task.pair.poses[1][0, :3] = torch.tensor([.20, .00, hover_z])
        task.pair.refresh(env)
        env.ee.copy_(env.xyz)
        r_hover = task.step(env, flags)
        assert r_hover[0] > 3.0  # reach + touch + grasp + lift + carry to hover
        # Oscillating away and back to hover_pos pays 0 (running max).
        task.pair.poses[1][0, :3] = torch.tensor([.15, -.05, hover_z + .04])
        task.pair.refresh(env)
        env.ee.copy_(env.xyz)
        assert task.step(env, flags)[0] == 0
        task.pair.poses[1][0, :3] = torch.tensor([.20, .00, hover_z])
        task.pair.refresh(env)
        env.ee.copy_(env.xyz)
        assert task.step(env, flags)[0] == 0

        # Lower and release onto sponge.
        env.grasp.zero_()
        env.free.zero_()
        env.touch.zero_()
        task.pair.poses[1][0, :3] = torch.tensor([.20, .00, place_z])
        task.pair.poses[1][1, :3] = torch.tensor([.20, .00, brick_z])  # on floor, below base top
        task.pair.poses[1][2, :3] = torch.tensor([.20, .00, place_z])
        task.pair.poses[1][3, :3] = torch.tensor([.20, .00, place_z])
        # Offset 2.5 cm along sponge's local Y (half_y = 2.0 cm) -> outside rotated footprint!
        s45 = math.sin(math.pi / 4)
        task.pair.poses[1][4, :3] = torch.tensor([.20 - .025 * s45, .025 * s45, place_z])
        task.pair.velocities[0][3, 0] = 0.2  # moving base
        task.pair.refresh(env)
        flags.fill_(SUPPORT_CONTACT | TRAY_CONTACT)
        flags[:, 2] = SUPPORT_CONTACT | TRAY_CONTACT | FOREIGN_CONTACT
        r_rel = task.step(env, flags)
        assert r_rel[0] == pytest.approx(task.r.release, abs=1e-5)
        assert task.released[0] and not task.released[1] and not task.released[2] and not task.released[4]
        assert task.done_target(env)[0] and not task.done_target(env)[1:5].any()

        for _ in range(task.c.settle_ticks - 1):
            r_win = task.step(env, flags)
        assert env.success[0] and r_win[0] == pytest.approx(task.r.complete, abs=1e-5)
        assert not env.success[1:5].any()
        assert task.picked[0]  # hover_z (< 10 cm) counts as stack lift
        row = task.metrics(env)
        assert row["task_success_stack"] > 0 and "brick_on_sponge_lift" in row

        # Loaded stack must earn immediate carry reward below env.height (no dead zone).
        task.reset(env)
        task.switch_pending.zero_()
        sd_id = task.atomic_index["drop_on_sponge"]
        task.instruct(env, torch.full_like(task.goal, sd_id))
        task.drop_object.fill_(1)
        task._sync_active(env, task.goal, move_fixtures=False)
        task.loaded_place.fill_(True)
        task.pair.poses[0][:, :3] = torch.tensor([.20, .00, sponge_z])
        task.pair.poses[1][:, :3] = torch.tensor([.12, -.06, .065])  # below env.height=0.10
        task.pair.refresh(env)
        task.start_dist = task._target_dist(env)
        task.best.fill_(task._pre_setdown())
        flags, _ = prepare(env)
        env.grasp.fill_(True)
        env.free.fill_(True)
        env.touch.fill_(True)
        # Move 2 cm closer toward sponge's hover point while staying at z=0.065.
        hover_pos = torch.tensor([.20, .00, hover_z])
        delta = hover_pos - task.pair.poses[1][0, :3]
        step_pos = task.pair.poses[1][0, :3] + 0.02 * delta / delta.norm()
        task.pair.poses[1][0, :3] = step_pos
        task.pair.poses[1][1, :3] = step_pos
        task.pair.refresh(env)
        env.ee.copy_(env.xyz)
        env.ee[0, 2] += 0.015  # realistic imperfect reach (< 1.0)
        env.grasp[1] = False  # dropped mid-air: must earn 0
        env.free[1] = False
        r_sd = task.step(env, flags)
        expected_carry = (task.c.reward.carry / task.c.pitch) * 0.02
        assert r_sd[0] == pytest.approx(expected_carry, rel=1e-2)
        assert r_sd[1] == 0.0


def test_tabletop_bank_distractor_curriculum_isolates_and_restores(tmp_path, monkeypatch):
    import json
    from src.control.servo_target import ServoTargetLimiter
    from src.policy import instruction
    from src.workbench.sort import vocabulary

    cfg = config([
        "recipe=tabletop",
        "lift.worlds=96",
        "lift.curriculum.enabled=true",
        "lift.sort.touch=false",
        "lift.sort.loaded_drop=true",
        "lift.sort.stack=true",
        "lift.sort.loaded_stack=true",
        "lift.sort.holdout=null",
    ])
    w, n = cfg.lift, cfg.lift.worlds
    goals, _, _ = vocabulary(w.sort)
    raw = {text: torch.randn(384).tolist() for g in goals for text in instruction.phrasings(g)}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)

    model = lift_scene(w).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    joints = torch.tensor([int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)])
    with wp.ScopedDevice("cpu"):
        m = mjw.put_model(model, batch_sizes={"geom_rgba": n, "geom_size": n})
        d = mjw.make_data(model, nworld=n, nconmax=48, njmax=768)
        q = wp.to_torch(d.qpos)
        obj = model.geom("cube_geom").id
        start = int(model.joint("cube_joint").qposadr[0])
        env = SimpleNamespace(
            w=w, n=n, limit=w.episode_ticks, q=q, v=wp.to_torch(d.qvel), obj=obj, joints=joints,
            ee_id=model.site("gripperframe").id,
            drive=SimpleNamespace(limiter=ServoTargetLimiter(model, cfg.lift_env.action_scale)),
            steps=cfg.lift_env.n_substeps, required=w.hold_ticks * cfg.lift_env.n_substeps,
            half=wp.to_torch(m.geom_size)[:, obj], model=model, m=m, d=d,
            height=cfg.lift_env.target_height, audit=False, ee=torch.zeros(n, 3),
            sponge=q[:, start:start+7], targets=wp.full(n, obj, dtype=int),
            support_targets=wp.full(n, -1, dtype=int),
            render=lambda: None,
        )
        task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        assert task.layout_level == 0.0
        task.reset(env)

        # Unswitched worlds at level 0 park all non-required distractors.
        clean = ~task.switch_pending
        active_counts = task.pair.active.sum(1)
        fixture = task.drawer_goals[task.goal] | task.switch_goals[task.goal]
        is_stack = task.stack_goals[task.goal] | task.stack_drop_goals[task.goal]
        single_obj = ~fixture & ~is_stack
        assert (active_counts[clean & fixture] == 0).all()
        assert (active_counts[clean & single_obj] == 1).all()
        assert (active_counts[clean & is_stack] == 2).all()
        # Every inactive object is parked at x >= 2.0, every active object is on the desk.
        for i, body in enumerate(task.pair.poses):
            assert (body[~task.pair.active[:, i], 0] >= 2.0).all()
            assert (body[task.pair.active[:, i], 0] < 1.0).all()
        # Worlds scheduled for a mid-episode switch keep their full 3-4 object desk.
        if task.switch_pending.any():
            assert (active_counts[task.switch_pending] >= 3).all()

        # At layout_level=1.0, every world restores its full 3-4 object bank desk.
        task.layout_level = 1.0
        task.reset(env)
        assert (task.pair.active.sum(1) >= 3).all()

        # Audit mode always starts at full 3-4 object desks even with curriculum.enabled=true.
        env.audit = True
        audit_task = Sort(env, np.full(model.ngeom, -1, np.int32), TRAY, TRAY_WALL)
        assert audit_task.layout_level == 1.0
        audit_task.reset(env)
        assert (audit_task.pair.active.sum(1) >= 3).all()
