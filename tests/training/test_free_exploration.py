"""Reward-free collection cannot use a hold to infer an episode boundary."""
import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("torchrl")
from research.free_exploration import ExplorationEnv
from src.policy.settings import config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")
def test_hold_does_not_change_termination_or_privileged_inputs():
    cfg = config(["recipe=drawer_visual", "lift.worlds=16", "lift.bank_size=256"])
    env = ExplorationEnv(cfg)
    env.reset()
    before = env.observe()
    env.success[:] = True
    env.streak[:] = env.required
    state, critic = env.observe()
    torch.testing.assert_close((state, critic), before)
    assert not critic[:, state.shape[1]:].any()
    assert not env.done.any()
    reward = env.step(torch.ones_like(env.actions))
    assert not reward.any() and not env.done.any() and env.success.all()
    assert env.coverage()["cells"] > 0
