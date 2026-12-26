"""Privileged corrective labels. The learned controller never calls this at inference."""

import numpy as np

from .commands import TOUCH
from .desk import CLOSED, LIFT, SPEED, Desk, length


def correction(env: Desk, footprint: bool = False) -> np.ndarray:
    xy = env.hand[:, :2]
    z = env.hand[:, 2]
    d = env.subject - xy
    error = length(d)
    touch = env.verb == TOUCH
    safe = np.clip(1.15 * error - 16, 2, 78)
    align = (error < 13) & (z < 12)
    # If the previous closure missed, first finish reopening.
    close = align & ~touch & (env.jaw > CLOSED)
    jaw = np.where(close, -1.0, 1.0)
    height = safe
    loaded = env.held >= 0
    correct = env.held == env.item
    placing = correct & env.place
    jaw[correct] = -1
    height[correct] = 103
    d[loaded] = 0
    carry = placing & (z >= LIFT - 1)
    # Once over the tray, lower until the object clears the rim for release.
    to_bin = env.goal - env.subject
    on_target = env.inside() if footprint else length(to_bin) < 10
    lower = placing & on_target & env.elevated
    d[carry | lower] = to_bin[carry | lower]
    height[lower] = 32
    jaw[lower & (z <= 40)] = 1
    finish = env.place & env.placed
    d[finish] = 0
    height[finish] = 100
    jaw[finish] = 1
    return np.clip(np.column_stack((d / SPEED[:2], (height - z) / SPEED[2], jaw)), -1, 1).astype(
        "f"
    )
