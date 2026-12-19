"""Recurrent inference, sequence updates and segmentation share the resized encoders."""
import pytest
import torch

from research.train_wrist import Policy, Segmentation
from research.wrist import config


@pytest.mark.parametrize("channels,extra,hidden,layers", [
    (32, 0, 128, 1), (16, 1, 64, 2), (64, 3, 512, 3),
])
def test_network(channels, extra, hidden, layers):
    w = config(["wrist.gru=true", "wrist.alignment=true", "wrist.size=64",
                "wrist.input_mode=area2", f"wrist.network.channels={channels}",
                f"wrist.network.extra_convs={extra}", f"wrist.network.hidden={hidden}",
                f"wrist.network.layers={layers}"]).wrist
    net = Policy(w, 12, 24)
    decoder = Segmentation(net)
    rgb, state = torch.rand(6, 64, 64, 3), torch.rand(6, 12)
    actions, _, _, final = net(rgb, state, steps=3)
    carry = None
    for frame, proprio in zip(rgb.chunk(3), state.chunk(3), strict=True):
        _, _, _, carry = net(frame, proprio, carry)
    assert final.shape == (layers, 2, hidden)
    torch.testing.assert_close(final, carry)
    masks = decoder(net, rgb)
    assert masks.shape == (6, 2, 16, 16)
    (actions.sum() + masks.sum()).backward()
    assert net.gru.weight_ih_l0.grad is not None
