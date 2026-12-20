"""Cross-check scalar and batched placement with the same edge cases."""
import numpy as np
import torch

from src.tasks.placement import placement


def test_placement_boundaries_match_across_backends():
    # Carry over destination, graze the rim, settle against the wall, leave,
    # then return by pushing. A previous visit must not authorize the push.
    low = np.array([-.064, -.070])
    high = np.array([.061, .070])
    extent = np.array([.03, .02])
    memory = False
    batch = torch.tensor([False])
    for x, grip, support, clear, expected in [
        (0., True, False, False, (True, True, False, False)),
        (-.036, False, True, True, (True, False, False, False)),
        (-.0341, False, False, True, (True, True, False, False)),
        (-.0341, False, True, False, (True, True, True, False)),
        (-.0341, False, True, True, (True, True, True, True)),
        (.062, False, False, True, (False, False, False, False)),
        (0., False, True, True, (False, False, False, False)),
    ]:
        xy = np.array([x, 0.])
        scalar = placement(xy, extent, low, high, rim=.012, carried=memory,
                           carrying=grip, on_base=support, clear=clear)
        tensor = placement(torch.tensor(xy[None]), torch.tensor(extent[None]),
                           torch.tensor(low), torch.tensor(high), rim=.012, carried=batch,
                           carrying=torch.tensor([grip]), on_base=torch.tensor([support]),
                           clear=torch.tensor([clear]))
        assert scalar == expected == tuple(v.item() for v in tensor)
        memory, batch = scalar[0], tensor[0]


def test_flat_platform_has_no_wall_tolerance():
    _, _, _, released = placement(np.array([.0301, 0.]), np.array([.03, .02]),
                                  (-.06, -.06), (.06, .06), rim=0., carried=True,
                                  carrying=False, on_base=True, clear=True)
    assert not released
