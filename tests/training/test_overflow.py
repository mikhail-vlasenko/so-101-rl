"""Inject real Warp flags at the PPO boundary, without relying on a rare contact."""
import json
from types import SimpleNamespace

import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")
from src.policy.settings import config
from src.sim.env import CONSTRAINT_ROWS, SOLVER_LIMITS, ConstraintOverflow, LiftEnv
from src.training.runner import train


def test_overflow_classification():
    env = SimpleNamespace(overflow=torch.zeros(3, dtype=torch.int), q=torch.ones(3))
    env.overflow[0] = int(SOLVER_LIMITS)
    LiftEnv.check(env)
    env.overflow[1:] = int(mjw.OverflowType.NEFC)
    with pytest.raises(ConstraintOverflow) as error:
        LiftEnv.check(env)
    assert error.value.worlds == [1, 2]
    env.overflow[0] |= int(mjw.OverflowType.NARROWPHASE)
    with pytest.raises(RuntimeError, match="Warp overflow") as error:
        LiftEnv.check(env)
    assert not isinstance(error.value, ConstraintOverflow)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")
@pytest.mark.parametrize("expire", [False, True])
def test_drop_batch_before_update(tmp_path, monkeypatch, expire):
    pytest.importorskip("torchrl")
    cfg = config(["recipe=staged", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=8", "lift.ppo.batch=128",
                  "lift.ppo.epochs=1", "lift.curriculum.window_updates=2"])
    if expire:
        cfg.lift.seconds = .001
    else:
        cfg.lift.updates = 1
    original = LiftEnv.check
    attempts = []

    def overflow_once(env):
        attempts.append(env.xyz.clone())
        if len(attempts) == 1:
            env.overflow[2] |= int(mjw.OverflowType.NEFC)
            env.overflow[3] |= int(SOLVER_LIMITS)
        original(env)

    monkeypatch.setattr(LiftEnv, "check", overflow_once)
    out = tmp_path/"run"
    train(out, cfg)
    event = json.loads((out/"overflows.jsonl").read_text())
    assert event["njmax"] == CONSTRAINT_ROWS == 768
    assert event["world_ids"] == [2] and event["affected_worlds"] == 1
    assert event["completed_updates"] == event["steps"] == 0
    summary = json.loads((out/"curriculum.json").read_text())
    assert summary["passed_at"] is None
    rows = (out/"train.jsonl").read_text().splitlines()
    if expire:
        assert len(attempts) == 1 and not rows and summary["updates"] == 0
        assert (out/"final.pt").exists()
        return
    assert len(attempts) == 2 and not torch.equal(*attempts)
    row, = map(json.loads, rows)
    assert row["iteration"] == row["skipped_batches"] == 1
    assert row["seconds"] > event["seconds"]
    assert row["steps"] == row["active_steps"]
    assert "rolling_success" not in row
