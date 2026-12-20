"""Recurrent inference, sequence updates and segmentation share the resized encoders."""
import pytest
import torch
from omegaconf import OmegaConf

from src.eval import saved_config
from src.train import Policy, Segmentation
from src.lift_env import config


@pytest.mark.parametrize("channels,extra,hidden,layers", [
    (32, 0, 128, 1), (16, 1, 64, 2), (64, 3, 512, 3),
])
def test_network(channels, extra, hidden, layers):
    w = config([f"lift.network.channels={channels}",
                f"lift.network.extra_convs={extra}", f"lift.network.hidden={hidden}",
                f"lift.network.layers={layers}"]).lift
    net = Policy(w, 12, 24)
    decoder = Segmentation(net)
    rgb, state = torch.rand(6, w.size, w.size, 3), torch.rand(6, 12)
    actions, _, _, final = net(rgb, state, steps=3)[:4]
    carry = None
    for frame, proprio in zip(rgb.chunk(3), state.chunk(3), strict=True):
        _, _, _, carry = net(frame, proprio, carry)[:4]
    assert final.shape == (layers, 2, hidden)
    torch.testing.assert_close(final, carry)
    masks = decoder(net, rgb)
    assert masks.shape == (6, 2, net.rgb_size//2, net.rgb_size//2)
    (actions.sum() + masks.sum()).backward()
    assert net.gru.weight_ih_l0.grad is not None


def test_saved_architecture(tmp_path):
    w = config(["lift.network.actor=[64]", "lift.network.control=[32,32,32]",
                "lift.network.critic=[512,512]"]).lift
    path = tmp_path / "config.yaml"
    OmegaConf.save(w, path, resolve=True)
    net = Policy(saved_config(tmp_path).lift, 12, 24)
    expected = Policy(w, 12, 24)
    net.load_state_dict(expected.state_dict())
    rgb, state = torch.rand(2, w.size, w.size, 3), torch.rand(2, 12)
    torch.testing.assert_close(net.mean(rgb, state), expected.mean(rgb, state))
    old = OmegaConf.load(path)
    del old.network
    OmegaConf.save(old, path)
    legacy = Policy(saved_config(tmp_path).lift, 12, 24)
    original = Policy(config().lift, 12, 24)
    legacy.load_state_dict(original.state_dict())
    torch.testing.assert_close(legacy.mean(rgb, state), original.mean(rgb, state))


def test_first_close_checkpoint_retains_fixed_feedforward_behavior(tmp_path):
    w = config(["lift.memory=feedforward", "lift.ppo.noise_rho=0",
                "lift.ppo.adaptive_spread=false", "lift.input_mode=native"]).lift
    old = OmegaConf.to_container(w, resolve=True)
    for key in ("memory", "input_mode", "curriculum", "episode_ticks"):
        del old[key]
    del old["ppo"]["adaptive_spread"], old["ppo"]["noise_rho"]
    old["ppo"]["base_lr_ratio"] = .1
    OmegaConf.save(old, tmp_path/"config.yaml")
    loaded = saved_config(tmp_path).lift
    assert loaded.start == "close" and not loaded.curriculum.enabled
    assert loaded.memory == "feedforward" and loaded.episode_ticks is None
    original, restored = Policy(w, 12, 24), Policy(loaded, 12, 24)
    restored.load_state_dict(original.state_dict())
    rgb, state = torch.rand(2, w.size, w.size, 3), torch.rand(2, 12)
    torch.testing.assert_close(original.mean(rgb, state), restored.mean(rgb, state))
