"""Train visual localization jointly with actions, with optional pixel labels.

Use 2x2 non-overlapping convolutions on a 16² decimation of the wrist frame.
Store the patches explicitly so temporal minibatches can use one GEMM.
The four soft maps are learned from pixels. They can swap meanings when
trained from actions alone. Labels never enter the forward pass.
"""

import numpy as np
import torch
from torch import Tensor, nn

from .camera import BASE_SPAN, PIXELS, SCALE, SLOPE

GRID = PIXELS // 4


def patches(frame: np.ndarray) -> np.ndarray:
    pixels = frame[:, 1::2, 1::2]
    return (
        pixels.reshape(len(frame), GRID, 2, GRID, 2, -1)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(len(frame), GRID * GRID, -1)
    )


class SpatialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 5))
        axis = (torch.arange(GRID) + 0.5) / (GRID / 2) - 1
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(1))

    def forward(self, images: Tensor, height: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.conv(images.float() / 128 - 1)
        weights = logits.softmax(-1)[..., 1:].transpose(-1, -2)
        mass = weights.sum(-1, keepdim=True)
        xy = (weights @ self.grid) / (mass + 0.1)
        span = BASE_SPAN / SCALE + SLOPE * height
        slots = torch.cat((xy * span[..., None, None], torch.log1p(mass)), dim=-1)
        return slots, logits

    @staticmethod
    def segmentation(logits: Tensor, labels: Tensor) -> Tensor:
        log_probs = logits.log_softmax(-1)
        cost = -torch.gather(log_probs, -1, labels.long())
        return (cost * torch.where(labels == 0, 0.1, 1.0)).mean((-1, -2))
