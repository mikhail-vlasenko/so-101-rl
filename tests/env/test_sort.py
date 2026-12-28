"""One physical scene can take three instructions without leaking the tray side."""
import mujoco
import pytest
import torch

pytest.importorskip("mujoco_warp")

from src.policy.settings import config
from src.sim.scene import lift_scene
from src.workbench.sort import GOALS


def test_sort_scene_only_has_task_objects():
    w = config(["recipe=sort"]).lift
    model = lift_scene(w).compile()
    assert model.nu == 6 and model.joint("cube_joint").type == mujoco.mjtJoint.mjJNT_FREE
    assert {g.destination for g in GOALS} == {None, "teal_tray", "orange_tray"}
    for goal in GOALS[1:]:
        assert model.geom(goal.destination+"_base").size[2] == w.machine.base_height/2
    assert not (w.dr.scale or w.dynamics.scale or w.latency.enabled or w.hiwonder.enabled)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_sort_swaps_colors_and_instructions_independently():
    from src.sim.env import LiftEnv
    cfg = config(["recipe=sort", "lift.worlds=48", "lift.bank_size=256"])
    env = LiftEnv(cfg)
    task = env.sort
    assert env.noise_model is env.dynamics is env.lighting is env.desk is env.latency is None
    env.reset()
    assert (2*task.goal+task.swap).bincount().tolist() == [8]*6
    assert torch.equal(env.half, env.half[:1].expand_as(env.half))
    assert env.xyz[:, :2].std(0).min() > .005
    state, _ = env.observe()
    rgb = env.rgb.clone()
    task.instruct(env, (task.goal+1) % 3)
    changed, _ = env.observe()
    torch.testing.assert_close(env.rgb, rgb)
    torch.testing.assert_close(state[:, :24], changed[:, :24])
    assert (state[:, 24:] != changed[:, 24:]).any(1).all()
    # Repaint the same tray meshes with the opposite assignment.
    for side, ids in enumerate(task.trays):
        task.rgba[:, ids, :3] = task.colors[task.swap ^ (1-side), None]
    env.render()
    assert (rgb != env.rgb).any()
    torch.testing.assert_close(env.observe()[0], changed)
    task.instruct(env, torch.ones_like(task.goal))
    assert torch.equal(task.side, task.swap)
    task.instruct(env, torch.full_like(task.goal, 2))
    assert torch.equal(task.side, 1-task.swap)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_sort_requires_carry_and_stable_release_in_requested_color():
    from src.sim.env import LiftEnv
    from src.sim.geometry import SUPPORT_CONTACT, TRAY_CONTACT

    env = LiftEnv(config(["recipe=sort", "lift.worlds=12", "lift.bank_size=256"]))
    env.reset()
    task = env.sort
    task.instruct(env, torch.ones_like(task.goal))  # teal, on either side
    env.xyz[:, 0] = task.c.center_x
    env.xyz[:, 1] = task.c.pitch
    env.ee.zero_()
    env.load_buffer.zero_()
    env.flag_buffer.zero_()
    env.poses.zero_()
    flags = torch.zeros((env.steps, env.n), device=env.q.device, dtype=torch.int)
    env.xyz[:, 2] = env.height
    env.grasp.fill_(True)
    env.free.fill_(True)
    env.grasp[0] = False  # pushed, never carried
    task.step(env, flags)
    assert task.carried[1:].all() and not task.carried[0]
    env.grasp.zero_()
    env.free.zero_()
    flags.fill_(SUPPORT_CONTACT | TRAY_CONTACT)
    env.xyz[:, 2] = task.c.base_height + env.half[:, 2]
    for _ in range(task.c.settle_ticks - 1):
        task.step(env, flags)
    assert not env.done.any()
    task.step(env, flags)
    assert not env.done[0]
    assert torch.equal(env.success[1:], task.swap[1:] == 0)
    assert torch.equal(task.wrong[1:], task.swap[1:] == 1)
    assert env.done[1:].all()
    assert not task.step(env, flags)[1:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_sort_evaluation_replays_identical_scenes_with_each_instruction():
    from src.evaluation.rollout import reset_trial
    from src.sim.env import LiftEnv

    env = LiftEnv(config(["recipe=sort", "lift.worlds=12", "lift.bank_size=256"]), evaluation=True)
    for i, _ in enumerate(GOALS):
        reset_trial(env)
        env.sort.instruct(env, torch.full_like(env.sort.goal, i))
        state, _ = env.observe()
        if i == 0:
            pose, pixels, motor = env.q.clone(), env.rgb.clone(), state[:, :24].clone()
        else:
            assert torch.equal(env.q, pose)
            assert torch.equal(env.rgb, pixels)
            assert torch.equal(state[:, :24], motor)
        assert torch.equal(state[:, 24:], env.sort.instructions[i].expand(env.n, -1))
        env.step(torch.zeros_like(env.actions))


def test_layout_ramp_needs_both_colors_across_the_whole_window():
    from src.training.curriculum import Curriculum
    w = config(["recipe=sort_curriculum", "lift.curriculum.window_updates=2",
                "lift.curriculum.ramp_updates=4"]).lift
    schedule = Curriculum(w)
    def observe(i, teal, orange):
        return schedule.observe_layout(i, (teal, orange))
    assert observe(1, 1., 0.) is None
    assert observe(2, 1., 0.) == 0.
    assert schedule.level(3) == 0.
    observe(3, .7, .9)
    assert observe(4, .9, .7) == pytest.approx(.8)
    assert schedule.passed_at == 4
    assert schedule.level(6) == .5
    assert schedule.level(8) == 1.
    assert schedule.sort_position(1.)["stage"] == "target"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_layout_curriculum_only_changes_tray_assignment():
    from src.evaluation.rollout import reset_trial
    from src.sim.env import LiftEnv

    cfg = config(["recipe=sort_curriculum", "lift.worlds=48", "lift.bank_size=256"])
    env = LiftEnv(cfg)
    task = env.sort
    assert task.layout_level == 0.
    reset_trial(env)
    pose, command = env.q.clone(), task.command.clone()
    assert not task.swap.any()
    assert "swapped_success" not in task.metrics(env)
    for level, counts in [(.5, [12, 4]), (1., [8, 8])]:
        task.layout_level = level
        reset_trial(env)
        assert torch.equal(env.q, pose) and torch.equal(task.command, command)
        assert (2*task.goal+task.swap).bincount().tolist() == counts*3
        assert env.lighting is env.noise_model is env.dynamics is env.latency is None
    audit = LiftEnv(cfg, evaluation=True)
    assert (2*audit.sort.goal+audit.sort.swap).bincount().tolist() == [8]*6


def test_direction_goal_factors_and_fixed_sensors():
    from src.policy.instruction import encode, SIDES
    from src.workbench.sort import direct_goals
    w = config(["recipe=direction"]).lift
    assert not (w.dr.scale or w.dynamics.scale or w.latency.enabled or w.hiwonder.enabled)
    hold, left, right = map(encode, direct_goals(("sponge",), SIDES))
    assert left[:4] == right[:4] and left[4:] != right[4:]
    assert hold[2:4] == left[2:4] and not any(hold[4:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_direction_uses_identical_trays_and_side_commands():
    from src.sim.env import LiftEnv
    env = LiftEnv(config(["recipe=direction", "lift.worlds=12", "lift.bank_size=256"]))
    task = env.sort
    assert torch.equal(task.rgba[:, task.trays[0]], task.rgba[:, task.trays[1]])
    assert task.goal.bincount().tolist() == [4, 4, 4]
    assert (task.target_y[task.goal == 1] > 0).all()
    assert (task.target_y[task.goal == 2] < 0).all()
    assert env.observe()[0].shape == (env.n, 30)
    assert env.required == 15*env.steps


@pytest.mark.parametrize("recipe", ["sort", "selection"])
def test_mask_labels_match_the_trays_present(recipe):
    from src.workbench.masks import Masks
    w = config(["recipe="+recipe]).lift
    model = lift_scene(w).compile()
    masks = Masks(model, w.sort, "cpu")
    seg = torch.zeros((1, 64*64, 2), dtype=torch.int32)
    seg[..., 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
    seg[:, :64*32, 0] = model.geom("teal_tray_base").id
    seg[:, 64*32:, 0] = model.geom("orange_tray_base" if recipe == "sort" else "brick").id
    labels = masks.labels(seg)
    assert labels[:, 3, :8].all()
    assert labels[:, 3 if recipe == "sort" else 1, 8:].all()
    assert labels.sum() == 16*16
