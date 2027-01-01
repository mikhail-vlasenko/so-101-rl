"""Finite desk bank in metres and radians, without post-validation jitter.

Keep the sponge near/far pairing used by the evaluator. Rotate the other
five identities through the remaining slots. Park idle free joints separately
on the same infinite floor, out of camera range and clear of all fixtures.
"""
from dataclasses import dataclass
from math import cos, pi, sin

from src.workbench.world import TRAYS, half_size


TAP_LIMIT = .015  # maximum horizontal displacement during a tap (m)


@dataclass(frozen=True)
class Layout:
    poses: tuple
    trays: tuple
    mount: tuple = ()

    @property
    def active(self):
        return tuple(p[0] < 1. for p in self.poses)


def candidates(model, subjects):
    slots = ((.162, .042), (.257, -.041), (.166, -.041), (.254, .033))
    boxes = len(subjects)-1
    groups = []
    for rotation in range(boxes):
        count = min(len(subjects), 3 + rotation % 2)
        groups.append((0, *(1 + (rotation + j) % boxes for j in range(count - 1))))
    # Cover every pair of non-sponge objects in at least one 4-object desk
    # so arbitrary (A, B) stack goals always have matched near/far starts.
    seen = {(a, b) for g in groups for a in g for b in g if a < b}
    for i in range(1, len(subjects)):
        for j in range(i + 1, len(subjects)):
            if (i, j) in seen:
                continue
            third = max(
                (k for k in range(1, len(subjects)) if k not in (i, j)),
                key=lambda k: sum((min(a, k), max(a, k)) not in seen for a in (i, j)),
            )
            group = (0, i, j, third)
            groups.append(group)
            seen.update((a, b) for a in group for b in group if a < b)
    for rotation, active in enumerate(groups):
        sign = 1 if rotation % 2 == 0 else -1
        for swap in (0, 1):
            k = 2*rotation + swap
            poses = []
            for i, name in enumerate(subjects):
                z = half_size(model, name)[2]
                if i not in active:
                    poses.append((2.+i, -1., z, 1., 0., 0., 0.))
                    continue
                rank = active.index(i)
                slot = (sign*rank+k) % 4
                x, y = slots[slot]
                angle = (pi/2 + sign*(.18, -.24, -.12, .22)[slot])/2
                poses.append((x+.004*sign, y+.003*sign, z, cos(angle), 0., 0., sin(angle)))
            trays = tuple(tuple(model.body(name).pos + [sign*(1-2*i)*.014, .004*sign, 0.])
                          for i, name in enumerate(TRAYS))
            # Translate both devices as one rigid back rail, independently
            # of the two tray offsets. Neither passive joint is driven at reset.
            yield Layout(tuple(poses), trays, (0., .008*sign, 0.))
