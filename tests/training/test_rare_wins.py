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
