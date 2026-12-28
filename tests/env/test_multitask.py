"""Goal splits, target binding and same-scene counterfactuals for object selection."""
import pytest
import torch

pytest.importorskip("mujoco_warp")
import warp as wp

from src.policy.settings import config
from src.sim.env import LiftEnv
from src.policy.instruction import encode
from src.workbench.sort import vocabulary

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")


def test_held_out_command_is_only_in_eval_vocabulary():
    train = set()
    for recipe in ("direction", "selection", "composition"):
        w = config(["recipe="+recipe]).lift
        goals, names, allowed = vocabulary(w.sort)
        train.update(tuple(encode(goals[i])) for i in allowed)
    missing = tuple(encode(goals[names.index("brick_right")]))
    assert missing not in train and len(train) == 5
    assert {cmd[:4] for cmd in train} >= {missing[:4]}
    assert {cmd[4:] for cmd in train} >= {missing[4:]}
    all_goals, _, _ = vocabulary(config(["recipe=combined"]).lift.sort)
    assert train | {missing} == {tuple(encode(g)) for g in all_goals}


@GPU
@pytest.mark.parametrize("recipe,n", [("selection",24), ("combined",24), ("composition",20)])
def test_each_goal_has_both_orders_and_correct_physical_target(recipe, n):
    env = LiftEnv(config(["recipe="+recipe, f"lift.worlds={n}", "lift.bank_size=256"]))
    task = env.sort
    pair = task.pair
    env.reset()
    assert len(task.trays) == (1 if recipe == "selection" else 2)
    assert set(task.goal.tolist()) == set(task.allowed)
    for i in task.allowed:
        assert pair.order[task.goal == i].float().mean() == .5
    before, pixels, motor = env.q.clone(), env.rgb.clone(), env.observe()[0][:, :24].clone()
    for i, g in enumerate(task.goals):
        task.instruct(env, torch.full_like(task.goal, i))
        pose = pair.brick if g.subject == "brick" else pair.sponge
        assert torch.equal(env.xyz, pose[:, :3])
        assert (wp.to_torch(env.targets) == (pair.geom if g.subject == "brick" else env.obj)).all()
        assert torch.equal(env.q, before) and torch.equal(env.rgb, pixels)
        assert torch.equal(env.observe()[0][:, :24], motor)
    env.step(torch.zeros_like(env.actions))
    assert not env.table_contact.any()  # the non-target is also resting on the ground
    assert not env.free.any()
    assert torch.equal(env.xyz, pair.brick[:, :3])
    pair.sponge[:, 2] = env.height
    pair.refresh(env)
    task.step(env, wp.to_torch(env.flag_buffer))
    assert task.wrong_object.all() and env.done.all() and not env.success.any()


def test_holdout_rejects_exposure_in_the_parent_chain(tmp_path):
    from omegaconf import OmegaConf
    from src.workbench.sort import goal_history
    w = config(["recipe=composition", f"lift.init_checkpoint={tmp_path}/final.pt"]).lift
    direction = config(["recipe=direction"]).lift
    OmegaConf.save(direction, tmp_path/"config.yaml", resolve=True)
    with pytest.raises(ValueError, match="Cannot verify"):
        goal_history(w)
    OmegaConf.save(OmegaConf.create(dict(goal_history=goal_history(direction))), tmp_path/"config.yaml")
    assert "brick_right" not in goal_history(w)
    OmegaConf.save(OmegaConf.create(dict(goal_history=["brick_right"])), tmp_path/"config.yaml")
    with pytest.raises(ValueError, match="brick_right"):
        goal_history(w)


@GPU
def test_production_resets_keep_both_objects_visible():
    env = LiftEnv(config(["recipe=composition"]))
    for _ in range(24):
        env.reset()
        ids = env.workspace.seg[..., 0]
        assert (env.workspace.visible_pixels(env) >= env.w.workspace.min_pixels).all()
        assert ((ids == env.sort.pair.geom).sum(1) >= env.w.workspace.min_pixels).all()
        assert not env.workspace.blocked.numpy().any()
        assert env.sort.names.index("brick_right") not in env.sort.goal.tolist()


@GPU
def test_position_curriculum_only_swaps_objects_and_ignores_holdout():
    cfg = config(["recipe=composition", "lift.curriculum.enabled=true",
                  "lift.worlds=40", "lift.bank_size=256"])
    env = LiftEnv(cfg)
    task = env.sort
    assert len(task.gate_keys) == 5 and "brick_right_success" not in task.gate_keys
    for level in (0., .5, 1.):
        task.layout_level = level
        env.reset()
        assert not task.swap.any()
        assert (task.pair.sponge[:, 0] > task.pair.brick[:, 0]).float().mean() == level/2
        for i in task.allowed:
            assert task.pair.order[task.goal == i].float().mean() == level/2
        row = task.metrics(env)
        assert all(key in row for key in task.gate_keys)
        assert ("swapped_success" in row) == bool(level)
    audit = LiftEnv(cfg, evaluation=True)
    assert audit.sort.pair.order.float().mean() == .5


@GPU
def test_changing_which_target_is_scored_preserves_contact_semantics():
    from src.sim.geometry import SUPPORT_CONTACT, TRAY_CONTACT
    env = LiftEnv(config(["recipe=combined", "lift.worlds=12", "lift.bank_size=256"]))
    task = env.sort
    env.reset()
    flags = torch.zeros((env.steps, env.n), device=env.q.device, dtype=torch.int)
    env.ee.zero_()
    env.load_buffer.zero_()
    env.flag_buffer.zero_()
    env.poses.zero_()
    task.carried.fill_(True)
    env.xyz[:, 0] = task.c.center_x
    env.xyz[:, 1] = task.c.pitch
    env.xyz[:, 2] = task.c.base_height + env.half[:, 2]
    flags.fill_(SUPPORT_CONTACT | TRAY_CONTACT)
    for _ in range(task.c.settle_ticks):
        task.step(env, flags)
    assert task.supported.all() and task.released.all()
    assert torch.equal(env.success, ~task.hold & (task.side == 0))
    assert torch.equal(task.wrong, ~task.hold & (task.side == 1))


def test_composition_rejects_placement_exposure_inside_a_saved_chain(tmp_path):
    from omegaconf import OmegaConf
    from src.workbench.sort import goal_history
    w = config(["recipe=composition", f"lift.init_checkpoint={tmp_path}/final.pt"]).lift
    OmegaConf.save(OmegaConf.create(dict(goal_history=["switch_then_brick_right"])), tmp_path/"config.yaml")
    with pytest.raises(ValueError, match="brick_right"):
        goal_history(w)
