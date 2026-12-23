"""A test-only reachability witness. No waypoints are used in training or eval."""
import json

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


def test_drawer_passive():
    cfg = config(["recipe=drawer"])
    model = lift_scene(cfg.lift).compile()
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


def test_physical_pull():
    pull_and_lift(config(["recipe=drawer"]))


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
    w.hiwonder.segmentation_weight = .1
    with pytest.raises(ValueError, match="zero segmentation"):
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
def test_drawer_warp():
    cfg = config(["recipe=drawer", "lift.worlds=16", "lift.bank_size=256"])
    initial, actions = pull_and_lift(cfg)
    env = LiftEnv(cfg)
    env.reset()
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
    for action in torch.as_tensor(actions, device="cuda"):
        reward = env.step(action.expand(env.n, -1))
        rewards.append(reward)
        costs.append(env.tick_cost + r.effort*action.square().sum()
                     + r.table*env.table_contact + r.table_per_n*env.table_peak_n)
        unlocked.append(env.drawer.unlocked)
        successes.append(env.success)
    env.check()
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
