"""Scheduling, budget and GPU integration checks for staged wrist training."""
import copy
import json

import pytest
import torch

pytest.importorskip("mujoco_warp")
from research.eval_wrist import saved_config
from research.train_wrist import setup, train
from research.wrist import Wrist, config
from research.wrist_curriculum import Curriculum, apply_level, progress, validate
from research.wrist_replay import audit


def staged():
    return config(["+wrist_recipe=staged", "wrist.curriculum.window_updates=2",
                   "wrist.curriculum.ramp_updates=2",
                   "wrist.worlds=16", "wrist.horizon=8", "wrist.episode_ticks=8",
                   "wrist.ppo.batch=128", "wrist.ppo.epochs=1", "wrist.dr.scale=0.8",
                   "wrist.bank_size=256"])


def test_staged_recipe_is_opt_in():
    w = config().wrist
    assert not w.curriculum.enabled and w.total_steps is None
    assert not w.reopen_batches and not w.checker.transfer_batches
    w = config(["+wrist_recipe=staged", "wrist.reward.table=0.2"]).wrist
    validate(w)
    assert w.curriculum.enabled and w.reward.table == .2
    assert w.curriculum.basic.lift > w.reward.lift
    assert w.worlds*w.episode_ticks % w.ppo.batch == 0
    assert w.ppo.batch % w.episode_ticks == 0
    assert w.init_checkpoint is None and w.init_decoder is None
    assert not w.reopen_batches and not w.checker.transfer_batches
    assert w.ppo.adaptive_spread and w.latency.enabled and w.hiwonder.enabled


def test_rolling_training_success():
    w = config(["+wrist_recipe=staged"]).wrist
    schedule = Curriculum(w)
    # First ten batches fall one lift short. Replacing just the oldest
    # batch reaches exactly 90%, without waiting for another ten updates.
    for update in range(1, 10):
        assert schedule.observe(update, 0. if update == 1 else 1.) is None
    assert schedule.observe(10, 511/512) < .90
    assert schedule.passed_at is None and schedule.level(11) == 0.
    assert schedule.observe(11, 1/512) == .90
    assert schedule.passed_at == 11
    assert schedule.level(12) == .01
    assert schedule.observe(12, 0.) < .90
    assert schedule.level(13) == .02
    assert schedule.level(111) == schedule.level(112) == 1.
    assert schedule.passed_at == 11


def test_one_budget():
    w = staged().wrist
    validate(w)
    w.seconds = 60
    assert progress(w, 10, 123, 30, 2) == .5
    assert progress(w, 11, 234, 58, 2) is None
    w.total_steps = 300
    assert progress(w, 1, 150, 70, 5) == .5
    assert progress(w, 2, 301, 80, 5) is None
    w.updates = 3
    with pytest.raises(ValueError, match="either"):
        validate(w)
    w.total_steps = None
    assert progress(w, 2, 300, 80, 5) == 1.
    assert progress(w, 3, 500, 90, 5) is None


@pytest.mark.parametrize("key,value", [("threshold", 0), ("threshold", 1.1), ("window_updates", 0),
                                       ("ramp_updates", 1), ("window_updates", 1.5)])
def test_bad_schedule(key, value):
    w = staged().wrist
    w.curriculum[key] = value
    with pytest.raises(ValueError):
        validate(w)


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")


@gpu
def test_nominal_ramp():
    cfg = staged()
    w = cfg.wrist
    setup(w.seed)
    env = Wrist(copy.deepcopy(cfg))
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
        env.step(torch.zeros_like(env.actions))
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
def test_staged_training(tmp_path, monkeypatch):
    pytest.importorskip("torchrl")
    cfg = staged()
    w = cfg.wrist
    w.total_steps = 4*w.worlds*w.hold_ticks-1
    # Supply continuous loaded holds to the real training collector.
    substeps = Wrist.substeps
    ticks = []

    def held(env):
        ticks.append(env.tick)
        hit, grip, high = substeps(env)
        return hit, grip, torch.ones_like(high)

    monkeypatch.setattr(Wrist, "substeps", held)
    out = tmp_path/"staged"
    train(out, cfg)
    rows = [json.loads(line) for line in (out/"train.jsonl").read_text().splitlines()]
    assert [r["curriculum_level"] for r in rows] == [0., 0., .5, 1.]
    assert [r["rolling_success"] for r in rows if "rolling_success" in r] == [1., 1., 1.]
    assert len(ticks) == len(rows)*w.episode_ticks
    assert rows[-2]["steps"] < w.total_steps <= rows[-1]["steps"]
    assert (out/"step2.pt").exists()
    assert saved_config(out).wrist.reward == w.reward
    assert saved_config(out).wrist.dr.scale == .8
    summary = json.loads((out/"curriculum.json").read_text())
    assert summary["passed_at"] == 2 and summary["full_target_reached"]


@gpu
def test_expired_before_promotion(tmp_path):
    pytest.importorskip("torchrl")
    cfg = staged()
    cfg.wrist.seconds = .001
    out = tmp_path/"short"
    train(out, cfg)
    summary = json.loads((out/"curriculum.json").read_text())
    assert summary["passed_at"] is None and summary["final_level"] == 0.
    assert not summary["full_target_reached"] and (out/"final.pt").exists()
    assert "rolling_success" not in json.loads((out/"train.jsonl").read_text())
    audit(out)
    result = json.loads((out/"eval_unassisted/metrics.json").read_text())
    assert result["worlds"] == cfg.wrist.worlds
    for mode in ("mean", "sample", "nominal"):
        assert 0 <= result[mode]["ten"] <= result["worlds"]
