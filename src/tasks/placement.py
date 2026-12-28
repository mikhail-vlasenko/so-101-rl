"""Placement rules shared by scalar MuJoCo and batched wrist environments.

Callers supply the destination-relative XY position, projected box half
extents, evidence of a valid carry, and contacts at their sampling rate.
The drawer moves along X but does not rotate. The machine uses symmetric
bounds per lane, so it can fold the two return lanes onto the same rectangle.
Only the task knows which pickup qualifies or which destination is correct.
"""
from dataclasses import dataclass

import torch


WALL_COMPRESSION_M = .0005


@dataclass(frozen=True)
class Support:
    """Interior limits relative to the moving floor geom, in metres."""
    geom: str
    low: tuple[float, float]
    high: tuple[float, float]
    rim: float

    def center(self, model, data):
        gid = model.geom(self.geom).id
        return data.geom_xpos[gid] + [0., 0., model.geom_size[gid, 2]]


def add_support(spec, name, xy, *, half, height, rim, wall, color):
    """Add a square tray or flat platform. Return its usable interior."""
    import mujoco

    if min(height, half) <= 0 or rim < 0 or (rim and not 0 < wall < half):
        raise ValueError("Invalid support dimensions")
    body = spec.worldbody.add_body(name=name, pos=[*xy, 0])

    def box(part, pos, size):
        body.add_geom(name=name+part, type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=pos, size=size, rgba=[*color, 1])

    box("_base", [0, 0, height/2], [half, half, height/2])
    if rim:
        z = height+rim/2
        for sign in (-1, 1):
            edge = sign*(half-wall/2)
            box(f"_x{sign}", [edge, 0, z], [wall/2, half, rim/2])
            box(f"_y{sign}", [0, edge, z], [half-wall, wall/2, rim/2])
        half -= wall
    return Support(name+"_base", (-half, -half), (half, half), rim)


def footprint(quaternion, half):
    """Batched XY half extents. CPU callers already have the rotation matrix."""
    w, x, y, z = quaternion.unbind(1)
    rx = torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], 1)
    ry = torch.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], 1)
    return torch.stack([(rx.abs()*half).sum(1), (ry.abs()*half).sum(1)], 1)


def placement(xy, extent, low, high, *, rim, carried, carrying, on_base, clear):
    """Return carry memory, current arrival, support and release (NumPy or Torch).

    A corner brushing a wall may temporarily prevent release. Moving the
    center out loses the carry entirely, so a later push cannot earn credit.
    Only a walled destination allows small soft-contact penetrations. Its
    own walls neither support the object nor disqualify an actual release.
    """
    centered = ((xy >= low) & (xy <= high)).all(-1)
    tolerance = WALL_COMPRESSION_M if rim else 0.
    inside = ((xy-extent+tolerance >= low) & (xy+extent-tolerance <= high)).all(-1)
    carried = centered & (carried | (carrying & inside))
    over = carried & inside
    supported = over & on_base
    return carried, over, supported, supported & clear


def settled(released, distance, speed, spin, cfg):
    """Require withdrawal from the object and slow linear and angular motion."""
    return released & (distance >= cfg.withdraw) & (speed < cfg.speed) & (spin < cfg.spin)
