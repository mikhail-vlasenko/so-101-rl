"""Train visual localization jointly with actions, with optional pixel labels.

Use 2x2 non-overlapping convolutions on a 16² decimation of the wrist frame.
Store the patches explicitly so temporal minibatches can use one GEMM.
On the neutral-tray study, the four motion maps are independent of the
four-class auxiliary head. Their positions are normalized image coordinates.
Only the original colored-tray comparison shares logits with the pixel labels
and projects them using height. Labels never enter the forward pass.
"""

import numpy as np
import torch
from torch import Tensor, nn

from .camera import BASE_SPAN, PIXELS, SCALE, SLOPE

GRID = PIXELS // 4
DEFAULT_MAPS = 4


def patches(frame: np.ndarray) -> np.ndarray:
    pixels = frame[:, 1::2, 1::2]
    return (
        pixels.reshape(len(frame), GRID, 2, GRID, 2, -1)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(len(frame), GRID * GRID, -1)
    )


class SpatialCNN(nn.Module):
    def __init__(self, color: bool, maps: int = DEFAULT_MAPS):
        super().__init__()
        if color and maps != DEFAULT_MAPS:
            raise ValueError("Color maps correspond to four fixed classes")
        self.color = color
        self.maps = maps
        # Colored trays have four foreground classes and background. Neutral
        # trays use independent feature maps plus four training logits.
        channels = 4 * maps
        self.conv = nn.Sequential(
            nn.Linear(12, channels), nn.SiLU(), nn.Linear(channels, 5 if color else maps + 4)
        )
        axis = (torch.arange(GRID) + 0.5) / (GRID / 2) - 1
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(1))
        if not color:
            # Emphasize local alignment without assigning either tray to
            # a world side. The fixed window is entirely in image space.
            window = torch.exp(-2 * self.grid.square().sum(-1, keepdim=True))
            self.register_buffer("window", window, persistent=False)

    def forward(self, images: Tensor, height: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.conv(images.float() / 128 - 1)
        return self.pool(logits, height)

    def pool(self, logits: Tensor, height: Tensor) -> tuple[Tensor, Tensor]:
        if self.color:
            maps = logits.softmax(-1)[..., 1:]
        else:
            features, logits = logits.split((self.maps, 4), dim=-1)
            maps = features.sigmoid() * self.window
        weights = maps.transpose(-1, -2)
        mass = weights.sum(-1, keepdim=True)
        xy = (weights @ self.grid) / (mass + 0.1)
        strength = torch.log1p(mass)
        if self.color:
            span = BASE_SPAN / SCALE + SLOPE * height
            xy = xy * span[..., None, None]
        else:
            # Balance image offsets with the larger log area feature.
            xy = xy * 2
            strength = strength * 0.35
        slots = torch.cat((xy, strength), dim=-1)
        return slots, logits

    @staticmethod
    def segmentation(logits: Tensor, labels: Tensor) -> Tensor:
        log_probs = logits.log_softmax(-1)
        cost = -torch.gather(log_probs, -1, labels.long())
        return (cost * torch.where(labels == 0, 0.1, 1.0)).mean((-1, -2))
