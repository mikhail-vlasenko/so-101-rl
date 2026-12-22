"""A test-only reachability witness. No waypoints are used in training or eval."""
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from scipy.optimize import least_squares

pytest.importorskip("mujoco_warp")
import warp as wp

from src.control.servo_profile import ServoProfile
from src.control.servo_target import ServoTargetLimiter
from src.evaluation.runner import evaluate
from src.policy.model import Policy
from src.policy.settings import config
from src.sim.env import LiftEnv
from src.sim.scene import lift_scene
from src.training.runner import train
from real.twin.constants import DRIVE_SESSION


def test_brick_visible_mask_and_partial_reward():
    from src.sim.desk import mask_classes
    from src.sim.scene import LAYERS
    from src.tasks import drawer, lift

    cfg = config(["recipe=drawer_visual", "lift.drawer.object=brick"])
    w = cfg.lift
    model = lift_scene(w).compile()
    layers = [model.geom(name).id for name in LAYERS]
    classes = mask_classes(model, layers, drawer.mask_channels(w))
    assert {i for i, label in enumerate(classes) if label == 1} == set(layers)
    assert all(model.geom_bodyid[i] == model.body("cube").id for i in layers)
    assert classes[model.geom("tray").id] == 3
    assert classes[model.geom("pull_bar").id] == 4

    # Identical half-lifts before and after unlocking, plus a narrow approach.
    base = float(model.body("cube").pos[2])
    height = cfg.lift_env.target_height
    width = 2*float(model.geom("cube_geom").size[1])
    alignment = torch.zeros(3, 8)
    alignment[:, 3] = width/.02-2
    xyz = torch.zeros(3, 3)
    xyz[:, 2] = (base+height)/2
    env = SimpleNamespace(w=w, xyz=xyz, base_z=base, height=height, terminate=True,
                          drawer=SimpleNamespace(unlocked=torch.tensor([False, True, True])),
                          grasp=torch.tensor([True, True, False]), free=torch.ones(3, dtype=torch.bool),
                          streak=torch.zeros(3, dtype=torch.int), required=w.hold_ticks,
                          success=torch.zeros(3, dtype=torch.bool), actions=torch.zeros(3, 6),
                          table_contact=torch.zeros(3), table_peak_n=torch.zeros(3),
                          tick_cost=lift.dense_ceiling(w.reward), alignment=lambda: alignment,
                          substeps=lambda: (None, None, torch.zeros(1, 3, dtype=torch.bool)))
    partial = lift.step(env, torch.zeros(3), None)+env.tick_cost
    r = w.reward
    torch.testing.assert_close(partial, torch.tensor([
        0., r.reach+r.grip+.5*r.lift, r.reach+r.narrow*(1-width/r.span_m)]))
    assert not env.success.any()


@pytest.mark.parametrize("target", ["sponge", "brick"])
def test_drawer_passive(target):
    cfg = config(["recipe=drawer", f"lift.drawer.object={target}"])
    model = lift_scene(cfg.lift).compile()
    if target == "brick":
        from src.sim.objects import OBJECTS
        from src.sim.scene import LAYERS

        half, mass, rgb = OBJECTS["brick"]
        np.testing.assert_allclose(model.geom("cube_geom").size, half)
        np.testing.assert_allclose(model.geom("cube_geom").friction, [1.2, .01, .001])
        assert model.body("cube").mass[0] == pytest.approx(mass)
        assert model.site("cube_tag").pos[2] == pytest.approx(half[2])
        for name in LAYERS:
            np.testing.assert_allclose(model.geom(name).rgba[:3], rgb)
            np.testing.assert_allclose(model.geom(name).size[:2], half[:2])
    assert model.nu == 6
    data = mujoco.MjData(model)
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    # Park to the side so the hand cannot settle onto the pull bar.
    pose = list(cfg.lift.arm_high)
    pose[0] = cfg.lift.workspace.joint_high[0]
    data.qpos[joints] = data.ctrl[:] = data.act[:] = pose
    mujoco.mj_forward(model, data)
    start = data.body("cube").xpos.copy()
    mujoco.mj_step(model, data, nstep=150)
    contacts = [{model.geom(a).name, model.geom(b).name} for a, b in data.contact.geom]
    assert contacts and all(pair == {"cube_geom", "tray"} for pair in contacts), contacts
    assert abs(data.joint("drawer_slide").qpos[0]) < .001
    np.testing.assert_allclose(data.body("cube").xpos, start, atol=.001)


def pull_and_lift(cfg):
    """Solve nominal vertical approaches and replay through the fitted servo profile."""
    model = lift_scene(cfg.lift).compile()
    profile = ServoProfile(model.nu)
    scale = cfg.lift_env.action_scale
    limiter = ServoTargetLimiter(model, scale)
    data = mujoco.MjData(model)
    fk = mujoco.MjData(model)
    joints = limiter.jm.qposadr()

    def pose(x, z, jaw):
        def error(q):
            fk.qpos[joints] = [0, *q, 0, jaw]
            mujoco.mj_kinematics(model, fk)
            ee = fk.site("gripperframe").xpos
            return [ee[0]-x, ee[2]-z, .10*fk.body("gripper").xmat[2]]

        result = least_squares(error, cfg.lift.arm_high[1:4],
                               bounds=(limiter.low[1:4], limiter.high[1:4]))
        assert result.success
        return np.array([0, *result.x, 0, jaw])

    # Lower the closed jaws behind the bar, draw it towards the shoulder,
    # withdraw vertically, then straddle and lift the exposed sponge.
    trajectory = [(.284, .110, -.14, 8), (.284, .034, -.14, 15),
                  (.25, .034, -.14, 10), (.21, .034, -.14, 10),
                  (.17, .034, -.14, 10), (.148, .034, -.14, 10),
                  (.148, .108, -.14, 16), (.23, .110, .82, 14),
                  (.23, .024, .82, 20), (.23, .024, -.1, 15),
                  (.23, .14, -.1, 26), (.23, .14, -.1, 12)]
    initial = reference = pose(*trajectory[0][:3])
    data.qpos[joints] = data.ctrl[:] = data.act[:] = reference
    profile.reset(reference)
    limiter.reset(reference)
    actions = []
    for x, z, jaw, count in trajectory:
        for desired in np.linspace(reference, pose(x, z, jaw), count):
            action, reference, commands = limiter.policy_tick(
                reference, (desired-reference)/scale, [], profile, cfg.lift_env.n_substeps)
            actions.append(action)
            for cmd in commands:
                data.ctrl[:] = cmd
                mujoco.mj_step(model, data)
    assert data.joint("drawer_slide").qpos[0] > cfg.lift.drawer.open_m
    assert data.body("cube").xpos[2] > cfg.lift_env.target_height
    return initial, np.array(actions)


@pytest.mark.parametrize("target", ["sponge", "brick"])
def test_physical_pull(target):
    pull_and_lift(config(["recipe=drawer", f"lift.drawer.object={target}"]))


def test_drawer_curve_respects_training_budgets(tmp_path):
    from research.drawer_audit import checkpoints

    times = (248, 301, 585, 898, 1797)
    (tmp_path/"train.jsonl").write_text("".join(json.dumps({"seconds": t})+"\n" for t in times))
    for i in range(1, len(times)):
        (tmp_path/f"step{i}.pt").touch()
    chosen = checkpoints(tmp_path, [300, 600, 900], True)
    assert [t for t, _ in chosen] == [0, 248, 585, 898, 1797]
    periodic = checkpoints(tmp_path, [300, 1800], False, steps_only=True)
    assert periodic == [(248, tmp_path/"step1.pt"), (898, tmp_path/"step4.pt")]
    with pytest.raises(ValueError, match="No periodic checkpoint"):
        checkpoints(tmp_path, [10], False, steps_only=True)
    with pytest.raises(ValueError, match="--seconds"):
        checkpoints(tmp_path, [], False, steps_only=True)


def test_transfer_lift_preserves_actor_and_critic():
    old = Policy(config(["recipe=staged"]).lift, 24, 48)
    new = Policy(config(["recipe=drawer"]).lift, 24, 51)
    assert new.initialize(old.state_dict()) == "transfer"
    pixels = torch.rand(3, 64, 64, 3)
    motors = torch.randn(3, 24)
    torch.testing.assert_close(old(pixels, motors), new(pixels, motors))
    critic = torch.randn(3, 48)
    extra = torch.cat([critic[:, :-8], torch.randn(3, 3), critic[:, -8:]], 1)
    torch.testing.assert_close(old.critic(critic), new.critic(extra))


def test_sensor_transfer_reuses_actor_only():
    old = Policy(config(["recipe=staged", "lift.ppo.adaptive_spread=false"]).lift, 24, 48)
    w = config(["recipe=curious"]).lift
    new = Policy(w, 24, 51)
    original = {k: v.clone() for k, v in new.critic.state_dict().items()}
    assert new.initialize(old.state_dict()) == "scratch"
    pixels, motors = torch.rand(3, 64, 64, 3), torch.randn(3, 24)
    torch.testing.assert_close(old(pixels, motors), new(pixels, motors))
    torch.testing.assert_close(original, new.critic.state_dict())
    assert new.critic[0].in_features == 24 + w.network.hidden
    w.ppo.geometry_weight = .1
    with pytest.raises(ValueError, match="zero auxiliary"):
        Policy(w, 24, 51)


def test_reset_exploration_keeps_lift_mean():
    old = Policy(config(["recipe=staged", "lift.ppo.std=0.16"]).lift, 24, 48)
    w = config(["recipe=drawer", "lift.ppo.adaptive_spread=false"]).lift
    new = Policy(w, 24, 51)
    new.initialize(old.state_dict(), reset_spread=True)
    rgb, motors = torch.rand(3, 64, 64, 3), torch.rand(3, 24)
    torch.testing.assert_close(old.mean(rgb, motors), new.mean(rgb, motors))
    torch.testing.assert_close(new.logstd.exp(), torch.full((6,), w.ppo.std))
    with pytest.raises(ValueError, match="fresh spread"):
        new.initialize(old.state_dict(), spread_multiplier=2., reset_spread=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
@pytest.mark.parametrize("target", ["sponge", "brick"])
def test_drawer_warp(target):
    cfg = config(["recipe=drawer_visual", "lift.worlds=16", "lift.bank_size=256", f"lift.drawer.object={target}"])
    initial, actions = pull_and_lift(cfg)
    env = LiftEnv(cfg)
    env.reset()
    if target == "brick":
        a, b = env.workspace.layers
        rgb = env.desk.rgba[:, a, :3]
        torch.testing.assert_close(rgb, env.desk.rgba[:, b, :3])
        assert (rgb[:, 0] > 3*rgb[:, 1:].amax(1)).all()
    assert not env.workspace.visible_pixels(env).any()
    assert ((env.workspace.seg[..., 0] == env.drawer.handle).sum(1) >= cfg.lift.workspace.min_pixels).all()
    assert (env.drawer.position == 0).all()
    assert not env.drawer.opened.any()
    state, critic = env.observe()
    assert state.shape == (env.n, 24) and critic.shape == (env.n, 51)
    torch.testing.assert_close(critic[:, -8:], env.alignment())
    start, raw = env._pose_bank([initial]).expand(env.n, -1).chunk(2, 1)
    env.q[:, env.joints] = start
    wp.to_torch(env.d.act).copy_(start)
    wp.to_torch(env.d.ctrl).copy_(start)
    env.drive.reset(start, raw)
    env.render()
    env.capture_image()
    rewards, costs, unlocked, successes = [], [], [], []
    r = cfg.lift.reward
    seen = False
    for action in torch.as_tensor(actions, device="cuda"):
        reward = env.step(action.expand(env.n, -1))
        pixels = env.workspace.visible_pixels(env)
        if not seen and pixels.any():
            samples = (2*env.desk.scale*env.desk.cfg.samples)**2
            torch.testing.assert_close(env.desk.labels[:, 0].sum((1, 2))*samples, pixels.float())
            seen = True
        rewards.append(reward)
        costs.append(env.tick_cost + r.effort*action.square().sum()
                     + r.table*env.table_contact + r.table_per_n*env.table_peak_n)
        unlocked.append(env.drawer.unlocked)
        successes.append(env.success)
    env.check()
    assert seen
    locked = ~torch.stack(unlocked)
    paid = torch.stack(rewards)
    torch.testing.assert_close(paid[locked], -torch.stack(costs)[locked])
    assert not torch.stack(successes)[locked].any()
    assert ((paid > 0).sum(0) == 1).all()
    assert env.drawer.touched.all()
    assert env.drawer.opened.all()
    assert env.success.all()
    env.reset()
    assert not (env.drawer.opened | env.drawer.touched | env.success).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
def test_drawer_ppo_and_live_evaluation(tmp_path, request):
    pytest.importorskip("torchrl")
    # Training enables TF32 globally. Later CPU/GPU checkpoint comparisons
    # require the original matrix precision.
    precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(precision))
    cfg = config(["recipe=drawer", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256", "lift.updates=1"])
    run = tmp_path/"drawer"
    train(run, cfg)
    row = json.loads((run/"train.jsonl").read_text())
    assert row["active_steps"] == 256 and np.isfinite(row["loss"])
    evaluate(run, [], "final.pt", lift="policy")
    path, = run.glob("eval_drawer*_lift_policy*/metrics.json")
    result = json.loads(path.read_text())
    assert result["drive_session"] == DRIVE_SESSION
    assert result["horizon"] == 16 and result["paired"] is None
    assert row["active_fraction"] == 1 and row["episodes"] == 16
    assert "curriculum_progress" not in row
    assert result["conditions"]["dr_on"]["mean"]["success"] == result["history"][-1]["by_deadline"]
    assert result["conditions"]["dr_off"]["sample"]["short"] <= result["conditions"]["dr_off"]["sample"]["success"]
    for metric in ("handle_touch", "drawer_open", "drawer_peak_mm", "success"):
        assert metric in row and metric in result["history"][-1]
    assert (path.parent/"live.npz").is_file()
    assert not (path.parent/"shift_live.npz").exists()

    from research.drawer_audit import compare, reference_env
    audit = tmp_path/"paired"
    compare(reference_env(cfg, 1), [run], audit, [], True)
    first = json.loads((audit/"drawer-initial.json").read_text())
    final = json.loads((audit/"drawer-final.json").read_text())
    assert first["starts"] == final["starts"]
    assert first["wins"] + final["gained"] - final["lost"] == final["wins"]
    strict = tmp_path/"strict"
    compare(reference_env(cfg, 4), [run], strict, [], False)
    check = json.loads((strict/"drawer-final.json").read_text())
    assert check["starts"] == final["starts"]
    assert check["iterations"] == 4*final["iterations"]
    assert check["ls_iterations"] == 4*final["ls_iterations"]
