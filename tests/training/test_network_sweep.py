"""Recurrent inference, sequence updates and segmentation share the resized encoders."""
import pytest
import torch
from omegaconf import OmegaConf

from src.policy.checkpoint import load_policy, saved_config
from src.policy.model import Policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config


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
    expected = Policy(w, 12, 24)
    torch.save(expected.state_dict(), tmp_path / "final.pt")
    net = load_policy(tmp_path)
    assert not net.training
    rgb, state = torch.rand(2, w.size, w.size, 3), torch.rand(2, 12)
    torch.testing.assert_close(net.mean(rgb, state), expected.mean(rgb, state))
    old = OmegaConf.load(path)
    del old.network
    OmegaConf.save(old, path)
    original = Policy(config().lift, 12, 24)
    torch.save(original.state_dict(), tmp_path / "initial.pt")
    legacy = load_policy(tmp_path, "initial.pt")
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


@pytest.mark.parametrize("mode", ["native", "area2", "detail2"])
def test_prepared_replay_shares_mask_features_and_gradients(mode):
    """The joint pass must match separately scoring the raw policy and decoder."""
    torch.manual_seed(3)
    w = config([f"lift.input_mode={mode}", "lift.size=32"]).lift
    net = Policy(w, 12, 24)
    decoder = Segmentation(net)
    raw = torch.rand(6, w.size, w.size, 3, requires_grad=True)
    state = torch.randn(6, 12)
    # Exercise the recurrent path beyond its zero-initialized action head.
    torch.nn.init.normal_(net.readout.weight, std=.1)
    reference = net(raw, state, steps=3)
    masks = decoder(net, raw)
    labels = torch.rand_like(masks)

    def gradients(outputs, logits):
        objective = outputs[0].mean() + decoder.loss(logits, labels)
        return torch.autograd.grad(objective, [raw, *net.image.parameters(),
                                               *net.correction.encoder.parameters(),
                                               *decoder.parameters()])

    expected = gradients(reference, masks)
    prepared = net.prepare(raw)
    if mode == "area2":
        torch.testing.assert_close(prepared, raw.view(6, 16, 2, 16, 2, 3).mean((2, 4)))
    else:
        torch.testing.assert_close(prepared, raw)
    calls = []
    convolutions = [layer for layer in net.modules() if isinstance(layer, torch.nn.Conv2d)]
    hooks = [layer.register_forward_hook(lambda m, x, y: calls.append(m)) for layer in convolutions]
    output = net.forward_prepared(prepared, state, steps=3, decoder=decoder)
    for hook in hooks:
        hook.remove()
    assert all(calls.count(layer) == 1 for layer in convolutions)
    torch.testing.assert_close(output[:5], reference)
    torch.testing.assert_close(output[-1], masks)
    torch.testing.assert_close(gradients(output, output[-1]), expected)
