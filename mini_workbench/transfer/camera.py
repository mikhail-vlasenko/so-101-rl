"""32² top-down RGB proxy with a calibrated hand-relative crop.

The orthographic footprint expands with hand height. Both gripper fingers
occlude the image and carried items cover the tray interior. Labels train
the offline segmenter or joint encoder. The landmark estimator receives RGB,
camera mode and the measured hand position. No simulator object pose,
yaw, grasp or visibility flag enters it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .commands import ROOT
from .desk import BIN, FINGER_BASE, FINGER_HALF, FINGER_TRAVEL, HALF, Desk, layouts

SCALE = 100
BASE_SPAN = 75
SLOPE = 1.16

PIXELS = 32


def pixel_axis(pixels):
    return (np.arange(pixels, dtype="f") + 0.5) / (pixels / 2) - 1


AXIS = pixel_axis(PIXELS)
# Table, sponge, brick, red, green, neutral tray, fingers, two clutter colors.
PALETTE = np.array(
    [
        [98, 88, 77],
        [238, 201, 49],
        [50, 135, 218],
        [216, 64, 56],
        [45, 175, 82],
        [173, 96, 202],
        [37, 41, 43],
        [123, 115, 93],
        [75, 89, 102],
    ],
    "f",
)
LEVELS = 32
SEGMENTER = ROOT / "pixel_lookup.npy"


def projection(
    hand: np.ndarray, wrist: bool, zoom: float | np.ndarray = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    if wrist:
        return hand[:, :2], (BASE_SPAN + SLOPE * hand[:, 2]) * zoom
    return np.broadcast_to(np.array([0, 22], "f"), (len(hand), 2)), np.full(len(hand), 218, "f")


def render(
    env: Desk, wrist: bool, color: bool, zoom: float | np.ndarray = 1.0, *, pixels: int = PIXELS
) -> tuple[np.ndarray, np.ndarray]:
    center, span = projection(env.hand, wrist, zoom)
    axis = AXIS if pixels == PIXELS else pixel_axis(pixels)
    x = center[:, 0, None] + span[:, None] * axis
    y = center[:, 1, None] + span[:, None] * axis
    image = np.zeros((env.n, pixels, pixels), np.uint8)
    for i, xy in enumerate(env.layout.clutter.transpose(1, 0, 2)):
        visible = (np.abs(x - xy[:, 0, None])[:, None, :] < 14) & (
            np.abs(y - xy[:, 1, None])[:, :, None] < 8
        )
        image[visible] = 7 + i % 2
    for side in range(2):
        dx = np.abs(x - env.trays[:, side, 0, None])[:, None, :]
        dy = np.abs(y - env.trays[:, side, 1, None])[:, :, None]
        # Visible rim plus a central patch on the tray floor.
        tray = ((dx < BIN[0]) & (dy < BIN[1]) & ((dx > BIN[0] - 13) | (dy > BIN[1] - 13))) | (
            (dx < 17) & (dy < 17)
        )
        if color:
            image[tray & (env.layout.red[:, None, None] == side)] = 3
            image[tray & (env.layout.red[:, None, None] != side)] = 4
        else:
            image[tray] = 5
    for item in range(2):
        dx = (x - env.obj[:, item, 0, None])[:, None, :]
        dy = (y - env.obj[:, item, 1, None])[:, :, None]
        c = np.cos(env.layout.yaw[:, item, None, None])
        s = np.sin(env.layout.yaw[:, item, None, None])
        shape = (np.abs(c * dx + s * dy) < HALF[item, 0]) & (
            np.abs(c * dy - s * dx) < HALF[item, 1]
        )
        image[shape] = 1 + item
    finger_gap = FINGER_BASE + FINGER_TRAVEL * env.jaw
    gap = np.abs(y - env.hand[:, 1, None]) - finger_gap[:, None]
    fingers = (np.abs(gap) < FINGER_HALF)[:, :, None]
    image[fingers & (np.abs(x - env.hand[:, 0, None]) < 19)[:, None, :]] = 6
    rgb = np.clip(PALETTE[image] * env.layout.light, 0, 255).astype(np.uint8)
    return rgb, np.where(image < 6, image, 0)


class PixelCNN(nn.Module):
    """Two 1x1 convolutions. Quantized RGB permits exact table lookup at inference."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 24, 1), nn.SiLU(), nn.Conv2d(24, 6, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.layers(pixels.float() / (LEVELS / 2) - 1)


def quantize(rgb: np.ndarray) -> np.ndarray:
    return rgb // (256 // LEVELS)


def fit() -> None:
    torch.manual_seed(1201)
    torch.set_num_threads(1)
    net = PixelCNN()
    rng = np.random.default_rng(2711)
    pixels, targets = [], []
    for color in (False, True):
        env = Desk(layouts(256, rng), np.zeros(256, int))
        rgb, labels = render(env, False, color)
        pixels.append(quantize(rgb).reshape(-1, 3))
        targets.append(labels.ravel())
    x = torch.from_numpy(np.concatenate(pixels))
    y = torch.from_numpy(np.concatenate(targets)).long()
    opt = torch.optim.AdamW(net.parameters(), lr=0.03)
    weights = 1 / y.bincount().float().sqrt()
    for _ in range(350):
        idx = torch.randint(len(y), (2048,))
        pred = net(x[idx].T[None, :, :, None])[0, :, :, 0].T
        loss = nn.functional.cross_entropy(pred, y[idx], weight=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pixels = torch.cartesian_prod(*(torch.arange(LEVELS),) * 3)
        lookup = net(pixels.T[None, :, :, None]).argmax(1).reshape((LEVELS,) * 3)
        ROOT.mkdir(parents=True, exist_ok=True)
        np.save(SEGMENTER, lookup.numpy().astype(np.uint8))


def centers(
    rgb: np.ndarray,
    hand: np.ndarray,
    lookup: np.ndarray,
    wrist: bool,
    color: bool,
    zoom: float | np.ndarray = 1.0,
) -> np.ndarray:
    center, span = projection(hand, wrist, zoom)
    r, g, b = quantize(rgb).transpose(3, 0, 1, 2)
    classes = lookup[r, g, b]
    if not color:
        right = center[:, 0, None] + span[:, None] * AXIS >= 0
        classes = np.where(classes == 5, 3 + right[:, None, :], classes)
    result = np.zeros((len(hand), 4, 3), "f")
    for i in range(4):
        mask = classes == i + 1
        mx = mask.sum(axis=1, dtype="f")
        my = mask.sum(axis=2, dtype="f")
        count = mx.sum(1)
        # Partial components at a crop boundary produce biased centroids.
        # A zero slot reports no usable position for this frame.
        visible = (count >= 2) & ((mx[:, 0] + mx[:, -1] + my[:, 0] + my[:, -1]) == 0)
        mean = np.stack((mx @ AXIS, my @ AXIS), 1) / np.maximum(1, count[:, None])
        relative = center + span[:, None] * mean - hand[:, :2]
        result[visible, i, :2] = relative[visible] / SCALE
        result[visible, i, 2] = 1
    return result


if __name__ == "__main__":
    fit()
