"""Independent wrist evidence, using only RGB at inference.

Use the existing pixel CNN lookup for sponge, brick and one neutral tray
class. Measure visible bounding boxes and silhouette margins in image
coordinates. Restrict the tray to the central crop so a peripheral second
tray cannot inflate the box. There is no world projection, side, yaw or
requested item supplied to the segmenter. Occlusions can bias all estimates.
"""

from functools import lru_cache

import numpy as np

from mini_workbench.transfer.camera import SEGMENTER, quantize


@lru_cache(maxsize=1)
def lookup():
    return np.load(SEGMENTER)


def image_evidence(rgb):
    _n, side = rgb.shape[:2]
    r, g, b = quantize(rgb).transpose(3, 0, 1, 2)
    cls = lookup()[r, g, b]
    boxes, visible, features = [], [], []
    for label in (1, 2, 5):
        mask = cls == label
        if label == 5:
            pad = side // 5
            mask[:, :pad] = mask[:, -pad:] = False
            mask[:, :, :pad] = mask[:, :, -pad:] = False
        x = mask.any(1)
        y = mask.any(2)
        seen = x.any(1)
        # Distances inward from left, right, bottom and top of the image.
        edges = np.column_stack(
            (x.argmax(1), x[:, ::-1].argmax(1), y.argmax(1), y[:, ::-1].argmax(1))
        )
        box = (edges.astype("f") + 0.5) / side
        boxes.append(box)
        visible.append(seen)
        features.extend(
            (
                (box - 0.5) * seen[:, None] * 4,
                seen[:, None],
                mask.mean((1, 2), dtype="f")[:, None] * 10,
            )
        )
    for i in range(2):
        valid = visible[i] & visible[2]
        gaps = (boxes[i] - boxes[2]) * valid[:, None] * 10
        features.extend((gaps, gaps.min(1, keepdims=True)))
    return np.concatenate(features, 1).astype("f")
