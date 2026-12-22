"""A passive desktop drawer, pulled towards the base along -X.

The tray and handle are one rigid body. Only contact moves the object.
The roof and front panel hide the object at reset. All dimensions
are in metres. Opening is an episode milestone, never an action or bonus.
"""
import math

import torch

from src.sim.objects import configure_box
from src.tasks.placement import Support

EXTRA = 3
# Keep the sponge clear of the cabinet roof at full travel.
SPAWN_OFFSET_X = -.012


def enabled(w):
    return "drawer" in w and w.drawer.enabled


def mask_channels(w):
    """Keep the rendered labels and the auxiliary decoder in sync."""
    mode = w.drawer.masks if enabled(w) else "lift"
    return {"lift": 2, "tray": 3, "handle": 4}[mode]


def add_cabinet(spec, cfg, *, y):
    """Build the passive cabinet and return the moving tray as a placement target."""
    import mujoco

    if not 0 < cfg.open_m <= cfg.travel_m:
        raise ValueError("Drawer opening threshold must be within its travel")
    if min(cfg.damping, cfg.friction_n) < 0:
        raise ValueError("Drawer resistance must be nonnegative")
    shell = [.20, .29, .38, 1]
    wood = [.55, .33, .18, 1]
    pull = [.08, .74, .82, 1]

    def box(body, name, center, half, color):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=center,
                      size=half, rgba=color, density=320)

    case = spec.worldbody.add_body(name="cabinet", pos=[.300, y, 0])
    box(case, "cabinet_top", [.072, 0, .068], [.072, .084, .004], shell)
    box(case, "cabinet_back", [.141, 0, .032], [.003, .084, .032], shell)
    tray = spec.worldbody.add_body(name="drawer", pos=case.pos)
    tray.add_joint(name="drawer_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                   axis=[-1, 0, 0], limited=True, range=[0, cfg.travel_m],
                   damping=cfg.damping, frictionloss=cfg.friction_n)
    box(tray, "tray", [.067, 0, .007], [.067, .076, .003], wood)
    box(tray, "drawer_front", [0, 0, .033], [.003, .076, .029], wood)
    box(tray, "drawer_back", [.131, 0, .023], [.003, .076, .013], wood)
    box(tray, "pull_bar", [-.050, 0, .044], [.006, .052, .007], pull)
    for side, sign in (("left", 1), ("right", -1)):
        box(case, f"cabinet_{side}", [.069, sign*.081, .032], [.069, .003, .032], shell)
        box(tray, f"tray_{side}", [.065, sign*.073, .023], [.062, .003, .013], wood)
        box(tray, f"pull_{side}", [-.0235, sign*.048, .044], [.0205, .004, .007], pull)
    # The front and back panels are asymmetric about the moving tray origin.
    base = spec.geom("tray")
    front, back = spec.geom("drawer_front"), spec.geom("drawer_back")
    left, right = spec.geom("tray_left"), spec.geom("tray_right")
    low = (front.pos[0]+front.size[0]-base.pos[0], right.pos[1]+right.size[1]-base.pos[1])
    high = (back.pos[0]-back.size[0]-base.pos[0], left.pos[1]-left.size[1]-base.pos[1])
    rim = front.pos[2]+front.size[2]-base.pos[2]-base.size[2]
    return Support("tray", low, high, rim)


def add_drawer(spec, cfg):
    if cfg.object == "brick":
        target = spec.geom("cube_geom")
        configure_box(target, cfg.object)
        spec.site("cube_tag").pos[2] = target.size[2]
    elif cfg.object != "sponge":
        raise ValueError("Drawer object must be sponge or brick")
    support = add_cabinet(spec, cfg, y=0.)
    cube = spec.body("cube")
    bottom = spec.geom(support.geom)
    cube.pos = spec.body("drawer").pos + bottom.pos + [
        SPAWN_OFFSET_X, 0., bottom.size[2]+spec.geom("cube_geom").size[2]]
    cube.quat = [math.sqrt(.5), 0, 0, math.sqrt(.5)]


class Drawer:
    def __init__(self, env):
        model = env.model
        joint = model.joint("drawer_slide")
        self.travel = joint.range[1]
        self.threshold = env.w.drawer.open_m
        self.position = env.q[:, int(joint.qposadr[0])]
        self.velocity = env.v[:, int(joint.dofadr[0])]
        self.handle = model.geom("pull_bar").id
        self.support = model.geom("tray").id
        self.target = torch.tensor(model.body("drawer").pos + model.geom("pull_bar").pos,
                                   dtype=env.q.dtype, device=env.q.device)

    def privileged(self):
        return torch.stack([self.position/self.travel, self.velocity, self.opened], 1)

    def reset(self):
        self.peak = torch.zeros_like(self.position)
        self.opened = self.peak.bool()
        self.unlocked = self.opened
        self.touched = self.peak.bool()
        self.contact = self.peak.bool()

    def update(self, flags):
        # A hold can only start on the tick *after* crossing the threshold.
        self.unlocked = self.opened
        self.peak = torch.maximum(self.peak, self.position)
        self.opened = self.peak >= self.threshold
        self.contact = ((flags & 32) != 0).any(0)
        self.touched |= self.contact
