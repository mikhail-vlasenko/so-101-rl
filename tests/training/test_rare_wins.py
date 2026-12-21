"""Success-only replay must exclude neighboring failures and post-hold padding."""
import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("torchrl")
from tensordict import TensorDict

from src.training.ppo import SuccessMemory


def test_discount_only_the_successful_live_prefix():
    memory = SuccessMemory("critic", .5, 2, 1)
    ticks = torch.arange(12)
    batch = TensorDict(dict(valid=ticks < 9, state=ticks, action=ticks, rgb=ticks, critic=ticks),
                       batch_size=[12])
    reward = torch.arange(12.).view(4, 3)
    reward[3] = 1000  # padding must never propagate into live targets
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


def test_no_success_does_not_fill_memory_and_large_batches_stay_bounded():
    memory = SuccessMemory("actor", .99, 2, 1)
    ticks = torch.arange(8)
    batch = TensorDict(dict(valid=ticks >= 0, state=ticks, action=ticks, rgb=ticks, critic=ticks),
                       batch_size=[8])
    reward = torch.ones(2, 4)
    memory.remember(batch, reward, torch.zeros(4, dtype=torch.bool))
    assert memory.data is None
    memory.remember(batch, reward, torch.ones(4, dtype=torch.bool))
    assert memory.data["state"].tolist() == [[2, 6], [3, 7]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")
def test_mask_ramp_and_empty_replay_with_episodic_bonus(tmp_path):
    import json
    from src.policy.settings import config
    from src.training.runner import train

    cfg = config(["recipe=drawer_visual", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=8", "lift.hold_ticks=8",
                  "lift.ppo.init_spread_multiplier=1", "lift.ppo.batch=128", "lift.ppo.epochs=1", "lift.updates=3",
                  "lift.drawer.success_replay=true", "lift.drawer.ramp_masks=true",
                  "lift.drawer.curiosity.visual.encoder=ema"])
    folder = tmp_path/"ramp"
    train(folder, cfg)
    rows = list(map(json.loads, (folder/"train.jsonl").read_text().splitlines()))
    weight = cfg.lift.hiwonder.segmentation_weight
    assert [r["mask_weight"] for r in rows] == pytest.approx([0, weight/2, weight])
    assert "segmentation_loss" not in rows[0] and rows[-1]["segmentation_loss"] > 0
    assert all(r["bonus"] > 0 and r["replay_episodes"] == 0 and "replay_loss" not in r for r in rows)
