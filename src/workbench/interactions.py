"""Passive drawer and two-position vertical switch for the shared tabletop."""
import mujoco
import torch
import warp as wp

from src.sim.contacts import PULL_BAR, PADDLE
from src.sim.geometry import HANDLE_CONTACT, SWITCH_CONTACT
from src.tasks.drawer import add_cabinet, Drawer
from src.workbench.chains import FIXTURE_COMMANDS as COMMANDS
from src.policy.workbench_spec import resolve_workbench

TRAVEL = .05
HIGH = .85*TRAVEL
SPRING = 18.


def add_controls(spec, w):
    pitch = w.machine.pitch
    root = spec.worldbody
    if resolve_workbench(w.sort).uses_bank:
        root = root.add_body(name="fixture_mount", mocap=True)
    add_cabinet(spec, w.drawer, y=pitch, parent=root)
    for name in ("cabinet", "drawer"):
        spec.body(name).pos[0] = .348
    post = root.add_body(name="switch", pos=[.32, -pitch, 0])
    box = mujoco.mjtGeom.mjGEOM_BOX
    post.add_geom(name="switch_post", type=box, size=[.015, .044, .064],
                  pos=[0, 0, .064], rgba=[.17, .22, .32, 1])
    post.add_geom(name="indicator", type=box, size=[.013, .026, .003],
                  pos=[0, 0, .131], rgba=[.04, .07, .04, 1])
    lever = root.add_body(name="toggle", pos=[.28, -pitch, .046])
    lever.add_joint(name="toggle_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                    limited=True, range=[0, TRAVEL], axis=[0, 0, 1], damping=1.5)
    lever.add_geom(name="paddle", type=box, size=[.024, .031, .007],
                   mass=.025, rgba=[.98, .59, .06, 1])


@wp.kernel
def detent(q: wp.array2d[float], force: wp.array2d[float], pos: int, dof: int, weight: float):
    # Counterbalance gravity. A spring snaps to the nearer stop after crossing center.
    i = wp.tid()
    z = q[i, pos]
    stop = wp.where(z > TRAVEL*.5, TRAVEL, 0.)
    force[i, dof] = weight + SPRING*(stop-z)


@wp.kernel
def indicator(q: wp.array2d[float], colors: wp.array2d[wp.vec4], pos: int, light: int):
    i = wp.tid()
    colors[i, light] = wp.where(q[i, pos] >= HIGH, wp.vec4(.1, 1., .12, 1.), wp.vec4(.04, .07, .04, 1.))


class Controls:
    def __init__(self, env, jaw):
        model = env.model
        self.drawer = Drawer(env)
        joint = model.joint("toggle_slide")
        self.pos, self.dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.z = env.q[:, self.pos]
        self.speed = env.v[:, self.dof]
        self.light = model.geom("indicator").id
        toggle = model.body("toggle")
        self.weight = float(-toggle.mass[0]*model.opt.gravity[2])
        self.paddle = env.q.new_tensor(toggle.pos)
        self.mount = None
        if resolve_workbench(env.w.sort).uses_bank:
            i = int(model.body("fixture_mount").mocapid[0])
            self.mount = wp.to_torch(env.d.mocap_pos)[:, i]
        jaw[self.drawer.handle] = PULL_BAR
        jaw[model.geom("paddle").id] = PADDLE

    def reset(self, *, zero=False):
        if zero:
            self.drawer.position.zero_()
            self.z.zero_()
        else:
            self.drawer.position.copy_(torch.bernoulli(torch.full_like(self.z, .5))*self.drawer.travel)
            self.z.copy_(torch.bernoulli(torch.full_like(self.z, .5))*TRAVEL)

    def activate(self, drawer, switch, positive, *, reset_mask=None):
        """Update active fixture flags without moving physical drawer or switch poses."""
        self.active = drawer | switch
        self.switch = switch
        self.positive = positive
        start = self.progress()
        if reset_mask is None:
            self.start = start
            self.previous = start
            self.started_far = start <= .5
            self.touched = torch.zeros_like(drawer)
        else:
            self.start = torch.where(reset_mask, start, self.start)
            self.previous = torch.where(reset_mask, start, self.previous)
            self.started_far = torch.where(reset_mask, start <= .5, self.started_far)
            self.touched = self.touched & ~reset_mask

    def instruct(self, drawer, switch, positive):
        # Each commanded device must traverse its range. Other starts stay paired.
        start = (~positive).float()
        self.drawer.position.copy_(torch.where(drawer, start*self.drawer.travel, self.drawer.position))
        self.z.copy_(torch.where(switch, start*TRAVEL, self.z))

        self.activate(drawer, switch, positive)

    def progress(self):
        fraction = torch.where(self.switch, self.z/TRAVEL, self.drawer.position/self.drawer.travel)
        return torch.where(self.positive, fraction, 1-fraction).clamp(0, 1)

    def privileged(self):
        return torch.stack([self.drawer.position/self.drawer.travel, self.drawer.velocity,
                            self.z/TRAVEL, self.speed, self.touched], 1)

    def step(self, env, flags, task):
        d = self.drawer
        contact = torch.where(self.switch, ((flags & SWITCH_CONTACT) != 0).any(0),
                              ((flags & HANDLE_CONTACT) != 0).any(0))
        # A pre-opened drawer from a previous stage cannot earn credit
        # without first being on its far half. Include fast crossings.
        self.touched |= self.active & contact & ~task.done & (self.previous <= .5)
        self.started_far |= self.active & ~task.done & (self.previous <= .5)
        target = torch.where(self.switch[:, None], self.paddle, d.target)
        if self.mount is not None:
            target += self.mount
        target[:, 0] -= torch.where(self.switch, 0., d.position)
        target[:, 2] += torch.where(self.switch, self.z, 0.)
        distance = (env.ee-target).norm(dim=1)
        progress = self.progress()
        self.previous = progress
        threshold = torch.where(self.switch, HIGH/TRAVEL, d.threshold/d.travel)
        still = torch.where(self.switch, self.speed, d.velocity).abs() < task.c.speed
        ready = self.started_far & (progress >= threshold) & still
        task.rest = torch.where(self.active, (task.rest+1)*ready, task.rest)
        reward = task.c.reward
        reach = reward.reach*torch.exp(-(distance/reward.reach_width).square())
        moved = (progress - self.start).clamp_min(0)
        gain = reach + self.touched*task.r.handle + reward.carry*self.started_far*moved
        return gain, self.active & (task.rest >= task.c.settle_ticks)
