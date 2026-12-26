"""Scheduling, budget and GPU integration checks for staged wrist training."""
import copy
import json
import sys

import pytest
from hydra.errors import ConfigCompositionException
import torch
from omegaconf import OmegaConf

pytest.importorskip("mujoco_warp")
import warp as wp
from src.evaluation.replay import audit
from src.policy.checkpoint import saved_config
from src.policy.settings import config
from src.sim.env import setup, LiftEnv
from src.tasks.lift import dense_ceiling
from src.train import arguments
from src.training.curriculum import Curriculum, apply_level, lr_fraction, progress, validate
from src.training.runner import train
from sysid.fitted_drive import ARM_FIT


def staged():
    return config(["lift.curriculum.threshold=0.90", "lift.curriculum.window_updates=2",
                   "lift.curriculum.ramp_updates=2",
                   "lift.curriculum.easy_start_updates=2",
                   "lift.worlds=16", "lift.horizon=8", "lift.episode_ticks=8",
                   "lift.ppo.batch=128", "lift.ppo.epochs=1", "lift.dr.scale=0.8",
                   "lift.bank_size=256"])


def test_training_defaults_to_staged_gru():
    w = config().lift
    validate(w)
    assert w == config(["recipe=staged"]).lift
    assert w.memory == "gru" and w.curriculum.enabled
    assert w.worlds*w.episode_ticks % w.ppo.batch == 0
    assert w.ppo.batch % w.episode_ticks == 0
    assert w.init_checkpoint is None and w.init_decoder is None


def test_training_overrides_keep_the_checkpoint_path(monkeypatch, tmp_path):
    path = tmp_path / "long run, seed=2" / "step7.pt"
    monkeypatch.setattr(sys, "argv", ["train", "--run", "new", "recipe=drawer",
                       f"lift.init_checkpoint={json.dumps(str(path))}",
                       "lift.dr.scale=0.25", "lift.latency.enabled=true"])
    w = config(arguments().overrides).lift
    assert w.init_checkpoint == str(path)
    assert w.drawer.enabled and w.dr.scale == .25 and w.latency.enabled


@pytest.mark.parametrize("recipe", ["staged", "drawer", "curious", "drawer_visual",
                                    "sponge_machine", "sort", "sort_curriculum", "staged_drive", "continue_drive"])
def test_fixed_motor_model(recipe):
    overrides = [f"recipe={recipe}"]
    if recipe == "continue_drive":
        overrides.append("lift.parent_job=12")
    cfg = config(overrides)
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    w = cfg.lift
    assert "drive_fit" not in w and "drive_session" not in w
    assert w.dynamics.scale == (1. if recipe in ("staged_drive", "continue_drive") else 0.)


@pytest.mark.parametrize("override", ["lift.drive_fit=null", "lift.start=close", "lift.gru=true",
                                      "lift.transformer=true", "lift.ppo.base_lr_ratio=0.1",
                                      "lift.ppo.desired_kl=0.015",
                                      "lift.network.extra_convs=1", "lift.alignment=true"])
def test_removed_training_overrides_are_rejected(override):
    with pytest.raises(ConfigCompositionException):
        config([override])


def test_rolling_training_success():
    w = config(["lift.curriculum.easy_start_updates=0", "lift.curriculum.window_updates=2",
                "lift.curriculum.threshold=0.75", "lift.curriculum.ramp_updates=4"]).lift
    schedule = Curriculum(w)
    assert schedule.observe(1, .25) is None
    assert schedule.observe(2, 1.) == .625
    assert schedule.passed_at is None
    assert schedule.observe(3, .5) == .75
    assert schedule.passed_at == 3 and schedule.level(3) == 0.
    assert schedule.observe(4, 0.) < .75
    assert schedule.passed_at == 3 and schedule.level(4) == .25
    assert schedule.level(7) == schedule.level(8) == 1.


def test_fresh_window_after_easy_starts():
    schedule = Curriculum(staged().lift)
    rates = []
    counts = []
    for i, success in enumerate([1., 1., 1., .5, 1., 1.], 1):
        counts.append(schedule.easy_count(i))
        rates.append(schedule.observe(i, success))
    assert counts == [16, 16, 8, 0, 0, 0]
    assert rates == [None, 1., None, None, .75, 1.]
    assert schedule.easy_passed_at == 2 and schedule.passed_at == 6
    assert schedule.level(6) == 0 and schedule.level(7) == .5


def test_dynamics_recipe_and_continuation_paths(monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.delenv("SLURM_SUBMIT_DIR", raising=False)
    w = config(["recipe=staged_drive"]).lift
    assert w.dynamics.scale == 1.
    assert w.curriculum.approach_range == [0., 1.]
    assert w.curriculum.approach_noise == w.cube_noise
    assert w.init_checkpoint is None and w.init_decoder is None
    child = config(["lift.parent_job=12", "recipe=continue_drive"]).lift
    assert Path(child.init_checkpoint) == Path("outputs/policies/snellius-12/final.pt")
    old = tmp_path/"outputs/wrist/snellius-12"
    child = config(["recipe=continue_drive", "lift.parent_job=12", f'lift.parent_run="{old}"']).lift
    assert Path(child.init_decoder) == old/"segmentation.pt"
    assert Path(child.init_checkpoint) == old/"final.pt"


def test_finishing_beats_extending_a_partial_lift():
    w = staged().lift
    r = w.reward
    cost = dense_ceiling(r)
    assert cost >= r.reach + max(r.narrow, r.grip+r.lift)
    gamma = w.ppo.gamma
    finish = gamma**(w.hold_ticks-1)*r.success
    for height in (.8, .999, 1.):
        hover = r.reach + r.grip + r.lift*height - cost
        delay = sum(gamma**i * hover for i in range(15))
        assert delay + gamma**15*finish < finish


def test_one_budget():
    w = staged().lift
    validate(w)
    w.seconds = 60
    assert progress(w, 10, 123, 30, 2) == .5
    assert progress(w, 11, 234, 58, 2) is None
    # Wall-clock budgets decay LR over active steps (lr_steps), never elapsed seconds.
    w.ppo.lr_steps = 1000
    assert lr_fraction(w, 10, 250) == pytest.approx(.25)
    assert lr_fraction(w, 99, 1500) == 1.
    w.total_steps = 300
    assert progress(w, 1, 150, 70, 5) == .5
    assert lr_fraction(w, 1, 150) == pytest.approx(.5)
    assert progress(w, 2, 301, 80, 5) is None
    w.updates = 3
    with pytest.raises(ValueError, match="either"):
        validate(w)
    w.total_steps = None
    assert progress(w, 2, 300, 80, 5) == 1.
    assert lr_fraction(w, 1, 999) == pytest.approx(.5)
    assert lr_fraction(w, 2, 300) == 1.
    assert progress(w, 3, 500, 90, 5) is None
    w.ppo.lr_steps = 0
    with pytest.raises(ValueError, match="lr_steps"):
        validate(w)


@pytest.mark.parametrize("key,value", [("threshold", 0), ("threshold", 1.1), ("window_updates", 0),
                                       ("ramp_updates", 1), ("window_updates", 1.5),
                                       ("easy_start_updates", 1), ("easy_start_updates", -1)])
def test_bad_schedule(key, value):
    w = staged().lift
    w.curriculum[key] = value
    with pytest.raises(ValueError):
        validate(w)


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")


@gpu
def test_mixed_starts():
    cfg = staged()
    w = cfg.lift
    w.worlds = 256
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg))
    apply_level(env, w, 0.)
    for k in (256, 128, 0):
        env.easy_count = k
        env.reset()
        assert (env.workspace.visible_pixels(env) >= w.workspace.min_pixels).all()
        assert not wp.to_torch(env.workspace.blocked).any()
        assert not env.success.any() and not env.grasp.any()
        assert (env.half[:k] == env.workspace.nominal).all()
        assert (env.base_z[:k] == env.half[:k, 2]).all()
        assert (env.sponge[:k, 4:6] == 0).all()
        delta = env.ee[:k]-env.xyz[:k]
        if k:
            print("Approach offset (mm)", torch.quantile(delta*1000,
                  torch.tensor([0., .5, 1.], device="cuda"), dim=0).tolist())
            assert (delta[:, 2] > .025).all()
            assert .04 < delta[:, 2].median() < .06
            assert (delta[:, 2] < .08).all()
            assert (delta[:, :2].norm(dim=1) < .06).all()
            assert (env.xyz[:k, :2].std(0) > .009).all()
        if k < env.n:
            assert env.xyz[k:, 1].std() > .03
            assert (env.half[k:] != env.workspace.nominal).any()
    audit = LiftEnv(cfg, evaluation=True)
    assert audit.easy_count == 0 and audit.xyz[:, 1].std() > .03


@pytest.fixture
def held_ticks(monkeypatch):
    """Supply continuous loaded holds to the real training collector."""
    substeps = LiftEnv.substeps
    ticks = []

    def held(env):
        ticks.append(env.tick)
        hits, grip, high = substeps(env)
        return hits, grip, torch.ones_like(high)

    monkeypatch.setattr(LiftEnv, "substeps", held)
    return ticks


@gpu
def test_tick_cost_applies_until_success(held_ticks):
    cfg = staged()
    w = cfg.lift
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg))
    apply_level(env, w, 0.)
    env.easy_count = w.worlds
    env.reset()
    r = env.w.reward
    for tick in range(1, w.hold_ticks+2):
        reward = env.step(torch.zeros_like(env.actions))
        assert not env.grasp.any()
        reach = torch.exp(-(env.xyz-env.ee).square().sum(1)/r.reach_width**2)
        expected = r.reach*reach - dense_ceiling(r) + r.success*(tick == w.hold_ticks)
        torch.testing.assert_close(reward, expected)


@gpu
def test_nominal_ramp():
    cfg = staged()
    w = cfg.lift
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg))
    for level in (0., .5, 1.):
        apply_level(env, w, level)
        env.reset()
        assert env.w.reward.table == level*w.reward.table
        assert env.w.reward.table_per_n == level*w.reward.table_per_n
        assert env.w.reward.slide_per_m == level*w.reward.slide_per_m
        assert env.w.reward.narrow == level*w.reward.narrow
        assert env.w.reward.lift == (1-level)*w.curriculum.basic.lift+level*w.reward.lift
        assert env.noise_model.cfg.scale == level*w.dr.scale
        assert env.latency.cfg.camera_ms == [level*x for x in w.latency.camera_ms]
        assert env.tick_cost == dense_ceiling(env.w.reward)
        reward = env.step(torch.zeros_like(env.actions))
        assert (reward[~env.success] <= 1e-6).all()
        if level == 0:
            assert not env.noise_model.bias.any() and not env.noise_model.readout.any()
            assert not env.latency.age.any() and not env.latency.command.any()
            assert not env.latency.encoder.any() and not env.latency.dropped.any()
            assert not env.desk.blur.any() and not env.desk.params[:, 7].any()
            assert (env.desk.params[:, 5] == 1).all()
            assert (env.lighting.table == 1).all()
            assert (env.desk.rgba[:, env.desk.foam, :3] == env.desk.nominal_foam).all()
        else:
            assert env.latency.command.min() > 0
            assert env.noise_model.bias.abs().max() > 0
            assert env.desk.blur.max() > 0
    assert env.w.reward == w.reward and env.w.latency == w.latency


@gpu
def test_staged_training(tmp_path, held_ticks):
    pytest.importorskip("torchrl")
    cfg = staged()
    w = cfg.lift
    w.total_steps = 7*w.worlds*w.hold_ticks-1
    out = tmp_path/"staged"
    train(out, cfg)
    rows = [json.loads(line) for line in (out/"train.jsonl").read_text().splitlines()]
    assert [r["easy_fraction"] for r in rows] == [1., 1., .5, 0., 0., 0., 0.]
    assert [r.get("easy_success") for r in rows] == [1.]*3 + [None]*4
    assert [r.get("workspace_success") for r in rows] == [None]*2 + [1.]*5
    assert [r["curriculum_level"] for r in rows] == [0., 0., 0., 0., 0., .5, 1.]
    assert [r["rolling_success"] for r in rows if "rolling_success" in r] == [1.]*4
    assert len(held_ticks) == len(rows)*w.episode_ticks
    assert rows[-2]["steps"] < w.total_steps <= rows[-1]["steps"]
    assert (out/"step2.pt").exists() and (out/"step5.pt").exists()
    assert saved_config(out).lift.reward == w.reward
    assert saved_config(out).lift.dr.scale == .8
    summary = json.loads((out/"curriculum.json").read_text())
    assert summary["easy_passed_at"] == 2 and summary["final_easy_fraction"] == 0.
    assert summary["passed_at"] == 5 and summary["full_target_reached"]


@gpu
def test_expired_before_promotion(tmp_path):
    pytest.importorskip("torchrl")
    cfg = staged()
    cfg.lift.seconds = .001
    out = tmp_path/"short"
    train(out, cfg)
    summary = json.loads((out/"curriculum.json").read_text())
    assert summary["passed_at"] is None and summary["final_level"] == 0.
    assert not summary["full_target_reached"] and (out/"final.pt").exists()
    assert "rolling_success" not in json.loads((out/"train.jsonl").read_text())
    audit(out)
    result = json.loads((out/"eval_unassisted/metrics.json").read_text())
    assert result["worlds"] == cfg.lift.worlds
    for profile, prefix in [("dr_on", ""), ("dr_off", "nominal_")]:
        for action in ("mean", "sample"):
            name = "nominal" if prefix and action == "mean" else prefix+action
            rates = result["conditions"][profile][action]
            assert rates["success"] == result[name]["ten"]/result["worlds"]
            assert rates["short"] == result[name]["short"]/result["worlds"]
    for mode in ("mean", "sample", "nominal"):
        assert 0 <= result[mode]["ten"] <= result["worlds"]


@gpu
def test_fitted_staged_replay(tmp_path):
    pytest.importorskip("torchrl")
    cfg = config(["recipe=staged_drive", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=8", "lift.ppo.batch=128",
                  "lift.ppo.epochs=1", "lift.updates=2"])
    w = cfg.lift
    assert w.dynamics.scale == 1.
    assert w.curriculum.enabled and w.ppo.adaptive_spread
    out = tmp_path/"fit"
    train(out, cfg)
    assert OmegaConf.load(out/"config.yaml").drive_session == ARM_FIT.parent.name
    audit(out, out/"final.pt")
    result = json.loads((out/"eval_unassisted/metrics.json").read_text())
    assert result["drive_session"] == ARM_FIT.parent.name
    for mode in ("mean", "nominal"):
        assert result[mode] == result["reference_"+mode]
    with pytest.raises(FileExistsError, match="Audit already exists"):
        audit(out)

    # A global-spread actor has no adaptive head. Each policy must be built
    # with its own architecture, even though the same plant scores both.
    cfg.lift.ppo.adaptive_spread = False
    global_run = tmp_path/"global"
    train(global_run, cfg)
    audit(global_run, out/"final.pt")
    pair = json.loads((global_run/"eval_unassisted/metrics.json").read_text())
    assert pair["shared_weights"] == result["shared_weights"]
    assert pair["reference_mean"] == result["mean"]
    assert pair["reference_nominal"] == result["nominal"]


@gpu
def test_full_drive_continuation(tmp_path, monkeypatch):
    pytest.importorskip("torchrl")
    monkeypatch.setenv("SLURM_SUBMIT_DIR", str(tmp_path))
    small = ["lift.worlds=16", "lift.bank_size=256", "lift.horizon=8",
             "lift.episode_ticks=8", "lift.ppo.batch=128", "lift.ppo.epochs=1", "lift.updates=2"]
    parent = tmp_path/"outputs/policies/snellius-12"
    initial = config(["recipe=staged_drive", *small])
    train(parent, initial)
    cfg = config(["recipe=continue_drive", "lift.parent_job=12", *small])
    w = cfg.lift
    assert w.ppo.lr < initial.lift.ppo.lr
    assert w.ppo.adaptive_spread == initial.lift.ppo.adaptive_spread
    assert w.ppo.noise_rho == initial.lift.ppo.noise_rho
    assert not w.curriculum.enabled and w.dr.scale == w.dynamics.scale == 1.
    assert w.latency.enabled and w.reward == initial.lift.reward
    child = tmp_path/"continued"
    train(child, cfg)
    assert not (child/"curriculum.json").exists()
    before = torch.load(parent/"final.pt", weights_only=True)
    after = torch.load(child/"initial.pt", weights_only=True)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert (child/"segmentation.pt").is_file()
    audit(child, parent/"final.pt")
    result = json.loads((child/"eval_unassisted/metrics.json").read_text())
    assert result["reference_run"] == parent.name
    assert "reference_nominal" in result and "reference_mean" in result
