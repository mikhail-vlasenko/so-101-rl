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
    task.instruct((task.goal+1) % 3)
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
    task.instruct(torch.ones_like(task.goal))
    assert torch.equal(task.side, task.swap)
    task.instruct(torch.full_like(task.goal, 2))
    assert torch.equal(task.side, 1-task.swap)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_sort_requires_carry_and_stable_release_in_requested_color():
    from src.sim.env import LiftEnv
    from src.sim.geometry import SUPPORT_CONTACT, TRAY_CONTACT

    env = LiftEnv(config(["recipe=sort", "lift.worlds=12", "lift.bank_size=256"]))
    env.reset()
    task = env.sort
    task.instruct(torch.ones_like(task.goal))  # teal, on either side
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
        env.sort.instruct(torch.full_like(env.sort.goal, i))
        state, _ = env.observe()
        if i == 0:
            pose, pixels, motor = env.q.clone(), env.rgb.clone(), state[:, :24].clone()
        else:
            assert torch.equal(env.q, pose)
            assert torch.equal(env.rgb, pixels)
            assert torch.equal(state[:, :24], motor)
        assert torch.equal(state[:, 24:], env.sort.instructions[i].expand(env.n, -1))
        env.step(torch.zeros_like(env.actions))
