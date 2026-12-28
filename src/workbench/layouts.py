"""Finite four-object desk bank. Units are metres and radians.

Permute identities through all four slots. Each layout fixes the actual yaw,
tray mocap poses and object centers together. See reachability.py for the
fitted-drive admission check. No additional jitter after validation.
"""
from dataclasses import dataclass
from math import cos, pi, sin

from src.workbench.world import TRAYS, _geom_name


TAP_LIMIT = .015  # maximum horizontal displacement during a tap (m)


@dataclass(frozen=True)
class Layout:
    poses: tuple
    trays: tuple
    mount: tuple = ()


def candidates(model, subjects):
    for k in range(8):
        sign = 1 if k < 4 else -1
        slots = ((.162, .042), (.257, -.041), (.166, -.041), (.254, .041))
        poses = []
        for i, name in enumerate(subjects):
            slot = (sign*i+k) % 4
            x, y = slots[slot]
            angle = (pi/2 + sign*(.18, -.24, -.12, .22)[slot])/2
            z = model.geom(_geom_name(name)).size[2]
            poses.append((x+.004*sign, y+.003*sign, z, cos(angle), 0., 0., sin(angle)))
        trays = tuple(tuple(model.body(name).pos + [sign*(1-2*i)*.014, .004*sign, 0.])
                      for i, name in enumerate(TRAYS))
        # Translate both devices as one rigid back rail, independently
        # of the two tray offsets. Neither passive joint is driven at reset.
        yield Layout(tuple(poses), trays, (0., .008 if k % 4 < 2 else -.008, 0.))
