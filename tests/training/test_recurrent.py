"""The GRU sees the full instruction every tick, including during compact PPO replay."""
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from src.policy.checkpoint import load_policy
from src.policy.model import build_policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config
from src.training.ppo import PPO, action_params


@pytest.mark.parametrize("recipe,layers,goals", [
    ("sort", 1, 4), ("sort_curriculum", 1, 4), ("direction", 1, 6),
    ("selection", 1, 6), ("combined", 1, 6), ("composition", 1, 6), ("interactions", 2, 10),
])
def test_goal_every_tick_and_one_visual_path(tmp_path, recipe, layers, goals):
    w = config(["recipe="+recipe, f"lift.network.layers={layers}", "lift.episode_ticks=3",
                "lift.horizon=2", "lift.ppo.batch=6", "lift.ppo.epochs=1"]).lift
    net = build_policy(w, 24+goals, 56)
    assert sum(isinstance(m, torch.nn.Conv2d) for m in net.modules()) == 3
    assert net.gru.num_layers == layers
    decoder = Segmentation(net)
    rgb = torch.rand(6, 64, 64, 3)
    state = torch.randn(6, 24+goals)
    valid = torch.tensor([True, True, True, True, False, True])
    live = valid.nonzero().flatten()
    with torch.no_grad():
        episode = net.episode()
        actions = []
        for t in range(0, 6, 2):
            actions.append(episode.mean(rgb[t:t+2], state[t:t+2]))
        expected = torch.cat(actions)
        mean, _, features, _, logstd = net(rgb, state, steps=3)
        torch.testing.assert_close(mean, expected)
        # Compare with a GRU given complete observations and zero initial memory.
        inputs = torch.cat((features, state), dim=1).view(3, 2, -1)
        output, _ = net.gru(inputs)
        torch.testing.assert_close(net.actor(output.flatten(0, 1)), expected)
        # Change only the final instruction for a still-active world.
        altered = state.clone()
        altered[-1, 24:] = 0
        other, _, same_features, _, _ = net(rgb, altered, steps=3)
        torch.testing.assert_close(same_features, features)
        torch.testing.assert_close(other[:-1], mean[:-1])
        assert not torch.allclose(other[-1], mean[-1])
        replay = net(rgb[live], state[live], steps=3, positions=(live, 6))
        torch.testing.assert_close(replay[0], expected[live])
        torch.save(net.state_dict(), tmp_path/"final.pt")
        OmegaConf.save(w, tmp_path/"config.yaml", resolve=True)
        restored = load_policy(tmp_path)
        torch.testing.assert_close(restored(rgb, state, steps=3)[0], expected)

    learner = PPO(net, w.ppo)
    action = mean + torch.randn_like(mean)*logstd.exp()
    loc, scale = action_params(mean, logstd, action, net.rho, 2)
    labels = torch.rand_like(decoder(net, rgb))
    batch = TensorDict(dict(rgb=net.prepare(rgb), state=state, critic=torch.rand(6, 56),
                            action=action, valid=valid, advantage=torch.randn(6, 1),
                            value_target=torch.randn(6, 1), labels=labels,
                            loc=loc, scale=scale), batch_size=[6], device="cpu")
    batch["action_log_prob"] = learner.loss_fn.actor_network.get_dist(batch).log_prob(action)
    opt = torch.optim.Adam([*net.parameters(), *decoder.parameters()])
    stats = learner.update(opt, batch, decoder, w.hiwonder.segmentation_weight)
    assert stats["kl"] < 1e-5 and stats["segmentation_loss"].isfinite()
    assert (net.gru.weight_ih_l0.grad[:, -goals:].norm(dim=0) > 0).all()
    for param in (net.image[0].weight, decoder.decoder[0].weight):
        assert param.grad.norm() > 0


def test_direction_transfers_to_combined_with_fresh_exploration():
    parent = build_policy(config(["recipe=direction"]).lift, 30, 50)
    child = build_policy(config(["recipe=combined"]).lift, 30, 50)
    with torch.no_grad():
        parent.spread.bias.fill_(.2)
    assert child.initialize(parent.state_dict(), reset_spread=True) == "transfer"
    rgb = torch.rand(3, 64, 64, 3)
    state = torch.rand(3, 30)
    before, after = parent(rgb, state), child(rgb, state)
    torch.testing.assert_close(before[0], after[0])
    torch.testing.assert_close(before[3], after[3])
    assert not torch.equal(before[4], after[4])


@pytest.mark.parametrize("override", ["lift.alignment=true", "lift.memory=feedforward", "lift.network.extra_convs=1"])
def test_workbench_rejects_incompatible_architecture(override):
    w = config(["recipe=combined", override]).lift
    with pytest.raises(ValueError, match="Workbench"):
        build_policy(w, 30, 50)
