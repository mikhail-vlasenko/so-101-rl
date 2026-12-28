"""Recurrent inference, sequence updates and segmentation share the resized encoder."""
import pytest
import torch
from omegaconf import OmegaConf

from src.policy.checkpoint import load_policy
from src.policy.model import Policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config


@pytest.mark.parametrize("channels,hidden,layers", [(32, 128, 1), (16, 64, 2), (64, 512, 3)])
def test_network(channels, hidden, layers):
    w = config([f"lift.network.channels={channels}", f"lift.network.hidden={hidden}",
                f"lift.network.layers={layers}", "lift.network.visual_features=256"]).lift
    net = Policy(w, 12, 24)
    assert net.gru.input_size == 256 + 12
    decoder = Segmentation(net)
    rgb, state = torch.rand(6, w.size, w.size, 3), torch.rand(6, 12)
    actions, _, _, final = net(rgb, state, steps=3)[:4]
    carry = None
    for frame, proprio in zip(rgb.chunk(3), state.chunk(3), strict=True):
        _, _, _, carry = net(frame, proprio, carry)[:4]
    assert final.shape == (layers, 2, hidden)
    torch.testing.assert_close(final, carry)
    masks = decoder.predict(net, rgb)
    assert masks.shape == (6, 2, net.rgb_size//2, net.rgb_size//2)
    (actions.sum() + masks.sum()).backward()
    assert net.gru.weight_ih_l0.grad is not None


@pytest.mark.parametrize("recipe", [
    "staged", "staged_drive", "continue_drive", "drawer", "drawer_visual", "curious",
    "sponge_machine", "single_tray",
])
def test_saved_architecture(tmp_path, recipe):
    overrides = [f"recipe={recipe}", "lift.network.actor=[64]", "lift.network.critic=[512,512]"]
    if recipe == "continue_drive":
        overrides.append("lift.parent_job=42")
    w = config(overrides).lift
    path = tmp_path / "config.yaml"
    OmegaConf.save(w, path, resolve=True)
    expected = Policy(w, 24, 48)
    torch.save(expected.state_dict(), tmp_path / "final.pt")
    net = load_policy(tmp_path)
    assert not net.training
    assert sum(isinstance(m, torch.nn.Conv2d) for m in net.modules()) == 3
    rgb, state = torch.rand(2, w.size, w.size, 3), torch.rand(2, 24)
    mean, _, visual, _, _ = net(rgb, state)
    inputs = torch.cat((visual, state), dim=1).unsqueeze(0)
    hidden, _ = net.gru(inputs)
    torch.testing.assert_close(mean, net.actor(hidden[0]))
    torch.testing.assert_close(mean, expected.mean(rgb, state))


def test_spread_choice_preserves_initial_policy_critic_and_decoder():
    w = config().lift
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        adaptive = Policy(w, 24, 48)
        decoder = Segmentation(adaptive)
        w.ppo.adaptive_spread = False
        torch.manual_seed(43)
        fixed = Policy(w, 24, 48)
        other = Segmentation(fixed)
    shared = {k: v for k, v in adaptive.state_dict().items() if not k.startswith("spread.")}
    torch.testing.assert_close(fixed.state_dict(), shared, rtol=0, atol=0)
    torch.testing.assert_close(other.state_dict(), decoder.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["native", "area2"])
def test_prepared_replay_shares_mask_features_and_gradients(mode):
    """The joint pass must match separately scoring the raw policy and decoder."""
    torch.manual_seed(3)
    w = config([f"lift.input_mode={mode}", "lift.size=32"]).lift
    net = Policy(w, 12, 24)
    decoder = Segmentation(net)
    raw = torch.rand(6, w.size, w.size, 3, requires_grad=True)
    state = torch.randn(6, 12)
    reference = net(raw, state, steps=3)
    masks = decoder.predict(net, raw)
    labels = torch.rand_like(masks)

    def gradients(outputs, logits):
        objective = outputs[0].mean() + decoder.loss(logits, labels)
        return torch.autograd.grad(objective, [raw, *net.image.parameters(), *decoder.parameters()])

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
