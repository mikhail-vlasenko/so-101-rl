"""Privileged corrective labels. The learned controller never calls this at inference."""

import numpy as np

from .commands import HOLD, TOUCH
from .desk import HOLD_RADIUS, LIFT, SPEED, Desk, length


def correction(env: Desk, footprint: bool = False) -> np.ndarray:
    xy = env.hand[:, :2]
    z = env.hand[:, 2]
    d = env.subject - xy
    error = length(d)
    touch = env.verb == TOUCH
    safe = np.clip(1.15 * error - 16, 2, 78)
    align = (error < np.minimum(13, env.radius[env.row, env.item])) & (z < 12)
    # If the previous closure missed, first finish reopening.
    close = align & ~touch & (env.jaw > env.stall[env.row, env.item])
    jaw = np.where(close, -1.0, 1.0)
    height = safe
    loaded = env.held >= 0
    correct = env.held == env.item
    placing = correct & env.place
    jaw[correct] = -1
    height[correct] = 103
    d[loaded] = 0
    if env.strict_hold:
        # A mid-reach shift can put a hold outside the center corridor.
        x = env.subject[:, 0]
        recenter = correct & (env.verb == HOLD) & (np.abs(x) > HOLD_RADIUS)
        d[recenter, 0] = -x[recenter]
    carry = placing & (z >= LIFT - 1)
    # Once over the tray, lower until the object clears the rim for release.
    to_bin = env.goal - env.subject
    lifted = placing & env.elevated
    if env.width_grip:
        # An abrupt change from ascent to descent at a 10 mm threshold
        # produces conflicting labels for perceptually similar frames.
        # Keep aligning throughout descent and require containment to open.
        approach = np.maximum(length(to_bin) - 24, 0)
        height[lifted] = np.minimum(103, 32 + 1.6 * approach[lifted])
        carry |= lifted
        release = lifted & env.inside()
    else:
        on_target = env.inside() if footprint else length(to_bin) < 10
        release = lifted & on_target
        height[release] = 32
        carry |= release
    d[carry] = to_bin[carry]
    jaw[release & (z <= 40)] = 1
    finish = env.place & env.placed
    d[finish] = 0
    height[finish] = 100
    jaw[finish] = 1
    return np.clip(np.column_stack((d / SPEED[:2], (height - z) / SPEED[2], jaw)), -1, 1).astype(
        "f"
    )
