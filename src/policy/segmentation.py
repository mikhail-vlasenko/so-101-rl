"""Training-only mask decoder over the policy's existing spatial features."""
from torch import nn


class Segmentation(nn.Module):
    """Train the RGB features to predict visible surface coverage.

    The decoder is separate from Policy and never required by a rollout.
    """
    def __init__(self, net):
        super().__init__()
        self.decoder = nn.Sequential(nn.Conv2d(net.image[0].out_channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, net.mask_channels, 1))

    def forward(self, spatial):
        return self.decoder(spatial)

    def predict(self, net, rgb):
        """Predict masks from a raw wrist frame outside PPO."""
        return self(net.image.spatial(net.prepare(rgb)))

    @staticmethod
    def loss(logits, labels):
        prob = logits.sigmoid()
        dims = (0, 2, 3)
        dice = (2*(prob*labels).sum(dims)+1)/((prob+labels).sum(dims)+1)
        return 1-dice.mean()+nn.functional.binary_cross_entropy_with_logits(logits, labels)
