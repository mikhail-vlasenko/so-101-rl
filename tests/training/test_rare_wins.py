"""Success-only replay must exclude neighboring failures and post-hold padding."""
import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("torchrl")
from tensordict import TensorDict

from research.rare_wins import SuccessMemory


def test_discount_only_the_successful_live_prefix():
    memory = SuccessMemory("critic", .5, 2, 1)
    ticks = torch.arange(12)
    batch = TensorDict(dict(valid=ticks < 9, state=ticks, action=ticks, rgb=ticks, critic=ticks),
                       batch_size=[12])
    reward = torch.arange(12.).view(4, 3)
    reward[3] = 0
    memory.remember(batch, reward, torch.tensor([False, True, False]))
    assert memory.data["state"].tolist() == [[1, 4, 7, 10]]
    torch.testing.assert_close(memory.data["mc"], torch.tensor([[4.75, 7.5, 7., 0.]]))
    memory.remember(batch, reward, torch.tensor([True, False, True]))
    assert memory.data["state"].tolist() == [[0, 3, 6, 9], [2, 5, 8, 11]]


def test_longer_trace_preserves_shared_first_batch():
    from types import SimpleNamespace
    from research.rare_wins import retarget

    reward = torch.zeros(8, 2)
    reward[5, 0] = 2.
    valid = torch.ones_like(reward, dtype=torch.bool)
    valid[6:, 0] = False
    batch = TensorDict(dict(valid=valid.flatten(), critic=torch.zeros(16, 1),
                            value_target=torch.full((16, 1), -5.), advantage=torch.zeros(16, 1)), [16])
    p = SimpleNamespace(gamma=.99, gae_lambda=.97, center_by_tick=False)
    changed, _ = retarget(batch, {}, reward, SimpleNamespace(critic=torch.nn.Identity()), p)
    torch.testing.assert_close(changed["value_target"][0, 0], torch.tensor(2*(.99*.97)**5))
    assert changed["value_target"][10] == 2 and changed["value_target"][12] == 0
    assert (batch["value_target"] == -5).all() and not batch["advantage"].any()
