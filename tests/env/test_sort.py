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
def test_sort_accepts_stationary_release_in_requested_color():
    from src.sim.env import LiftEnv
    from src.sim.geometry import SUPPORT_CONTACT, TRAY_CONTACT

    env = LiftEnv(config(["recipe=sort", "lift.worlds=12", "lift.bank_size=256"]))
    env.reset()
    task = env.sort
    task.instruct(env, torch.ones_like(task.goal))  # teal, on either side
    env.xyz[:, 0] = task.c.center_x
    env.xyz[:, 1] = task.c.pitch
    env.ee.copy_(env.xyz)  # gripper right next to object: no withdrawal needed
    env.load_buffer.zero_()
    env.flag_buffer.zero_()
    env.poses.zero_()
    flags = torch.zeros((env.steps, env.n), device=env.q.device, dtype=torch.int)
    env.grasp.zero_()
    env.free.zero_()
    flags.fill_(SUPPORT_CONTACT | TRAY_CONTACT)
    env.xyz[:, 2] = task.c.base_height + env.half[:, 2]
    for _ in range(task.c.settle_ticks - 1):
        task.step(env, flags)
    assert not env.done.any()
    task.step(env, flags)
    assert torch.equal(env.success, task.swap == 0)
    assert torch.equal(task.wrong, task.swap == 1)
    assert env.done.all()
    assert not task.step(env, flags).any()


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


def test_partial_desks_exclude_absent_requests_from_paired_scores():
    """Four sponge starts, two with chargers. All real requests win, padding fails."""
    from types import SimpleNamespace
    from src.evaluation.sort import trial
    from src.workbench.world import Goal

    n = 4
    active = torch.tensor([[True, True], [True, True], [True, False], [True, False]])
    task = SimpleNamespace(
        pair=SimpleNamespace(expanded=True, active=active, order=torch.arange(n) % 2),
        swap=torch.zeros(n, dtype=torch.long), centers=torch.zeros(n, 2, 2),
        goals=(Goal("inside", "sponge", "left"), Goal("inside", "charger", "right")),
        names=["sponge_left", "charger_right"], allowed=[0], objects=torch.arange(2),
        direct=True, is_chain=False, controls=None, loaded_place=torch.zeros(n, dtype=torch.bool))
    w = config(["recipe=tabletop", "lift.episode_ticks=2"]).lift
    env = SimpleNamespace(n=n, w=w, sort=task, limit=2, height=.1, machine=None, drawer=None,
                          dynamics=None, latency=None, noise_model=None, joints=[0], q=torch.zeros(n, 1),
                          target=torch.zeros(n, 1), joint_limited=torch.zeros(n, 1, dtype=torch.bool),
                          xyz=torch.zeros(n, 3), half=torch.zeros(n, 3), rgb=None,
                          observe=lambda: (None, None), check=lambda: None)

    def reset():
        task.goal = torch.zeros(n, dtype=torch.long)
        env.tick = 0
        env.done = torch.zeros(n, dtype=torch.bool)

    def instruct(env, goal):
        assert active[torch.arange(n), goal].all()
        task.goal = goal

    def step(action):
        env.tick += 1
        # The second batch has two live charger requests and two padding rows.
        live = task.goal.bool() if task.goal.any() else torch.ones(n, dtype=torch.bool)
        env.done = env.success = task.picked = live
        env.touch = env.grasp = env.free = live
        task.wrong = task.wrong_object = env.table_contact = ~live
        env.overflow = (~live).int()
        env.table_peak_n = env.table_impulse_ns = (~live).float()

    env.reset, env.step, task.instruct = reset, step, instruct
    actor = SimpleNamespace(distribution=lambda rgb, state: (env.target, None))
    scores, condition = trial(env, SimpleNamespace(episode=lambda: actor, done=None))
    assert scores["successes"] == scores["trials"] == 6
    assert scores["all_goals"] == scores["held_out_success"] == scores["success"] == 1
    assert scores["wrong_tray"] == scores["wrong_object"] == scores["solver_limit"] == 0
    assert condition.scores["table_rate"] == 0


def test_partial_desk_evaluation_filters_stack_by_both_objects_and_stack_drop_by_base():
    from types import SimpleNamespace
    from src.evaluation.sort import trial
    from src.workbench.world import Goal

    n = 4
    # World 0: sponge+brick+charger; World 1: sponge+brick; World 2: sponge+charger; World 3: sponge only.
    active = torch.tensor([
        [True, True, True],
        [True, True, False],
        [True, False, True],
        [True, False, False],
    ])
    goals = (
        Goal("inside", "sponge", "left"),
        Goal("on", "brick", "charger"),     # valid only in world 0 (both brick and charger active)
        Goal("stack_drop", "drop", "charger"),  # valid in worlds 0 and 2 (charger active)
    )
    task = SimpleNamespace(
        pair=SimpleNamespace(expanded=True, active=active, order=torch.arange(n) % 2),
        swap=torch.zeros(n, dtype=torch.long), centers=torch.zeros(n, 2, 2),
        goals=goals, names=["sponge_left", "brick_on_charger", "drop_on_charger"],
        allowed=[0, 1, 2], objects=torch.tensor([0, 1, 0]), stack_bases=torch.tensor([0, 2, 2]),
        direct=True, is_chain=False, controls=None, loaded_place=torch.zeros(n, dtype=torch.bool),
    )
    w = config(["recipe=tabletop", "lift.episode_ticks=2"]).lift
    env = SimpleNamespace(n=n, w=w, sort=task, limit=2, height=.1, machine=None, drawer=None,
                          dynamics=None, latency=None, noise_model=None, joints=[0], q=torch.zeros(n, 1),
                          target=torch.zeros(n, 1), joint_limited=torch.zeros(n, 1, dtype=torch.bool),
                          xyz=torch.zeros(n, 3), half=torch.zeros(n, 3), rgb=None,
                          observe=lambda: (None, None), check=lambda: None)

    def reset():
        task.goal = torch.zeros(n, dtype=torch.long)
        env.tick = 0
        env.done = torch.zeros(n, dtype=torch.bool)

    def instruct(env, goal):
        task.goal = goal

    def step(action):
        env.tick += 1
        env.done = env.success = task.picked = torch.ones(n, dtype=torch.bool)
        env.touch = env.grasp = env.free = env.done
        task.wrong = task.wrong_object = env.table_contact = torch.zeros(n, dtype=torch.bool)
        env.overflow = torch.zeros(n, dtype=torch.int)
        env.table_peak_n = env.table_impulse_ns = torch.zeros(n)

    env.reset, env.step, task.instruct = reset, step, instruct
    actor = SimpleNamespace(distribution=lambda rgb, state: (env.target, None))
    scores, _ = trial(env, SimpleNamespace(episode=lambda: actor, done=None))
    # 4 valid sponge_left + 1 valid brick_on_charger + 2 valid drop_on_charger = 7 trials
    assert scores["trials"] == scores["successes"] == 7
    assert scores["stack_success"] == 1.0 and scores["stack_drop_success"] == 1.0
    assert scores["all_goals"] == 1.0 and scores["wrong_tray"] == 0.0
