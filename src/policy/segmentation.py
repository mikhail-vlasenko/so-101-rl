"""Training-only mask decoder over the policy's existing spatial features."""
import torch
from torch import nn


class Segmentation(nn.Module):
    """Train both RGB encoders to predict visible surface coverage.

    The decoder is separate from Policy and never required by a rollout.
    """
    def __init__(self, net):
        super().__init__()
        channels = net.image.spatial_channels + net.correction.encoder.spatial_channels
        self.decoder = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, net.mask_channels, 1))

    def forward(self, net, rgb):
        """Standalone masks for raw camera frames at evaluation time."""
        pixels = net.pixels(net.prepare(rgb))
        return self.decode(net.image.spatial(pixels), net.correction.encoder.spatial(pixels))

    def decode(self, first, second):
        return self.decoder(torch.cat((first, second), 1))

    @staticmethod
    def loss(logits, labels):
        prob = logits.sigmoid()
        dims = (0, 2, 3)
        dice = (2*(prob*labels).sum(dims)+1)/((prob+labels).sum(dims)+1)
        return 1-dice.mean()+nn.functional.binary_cross_entropy_with_logits(logits, labels)
