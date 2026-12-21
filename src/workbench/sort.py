"""Warp tasks with a shared instruction vocabulary and physical placement rules.

The color study supplies a color goal and hides the layout. Direct instructions
supply a side, with identical tray appearance. Both use goal-independent RGB,
and only the value function and reward have access to target coordinates.
"""
import math

import torch
import warp as wp

from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.lift import hold_progress
from src.tasks.placement import footprint, placement, settled
from src.workbench.world import Goal, TRAYS, TRAY_COLORS, add_fixture

GOALS = (Goal("hold", "sponge"), *(Goal("inside", "sponge", name) for name in TRAYS))


SIDES = ("left", "right")
SUBJECTS = ("sponge", "brick")


def direct_goals(subjects, sides):
    return tuple(Goal("hold" if side is None else "inside", subject, side)
                 for subject in subjects for side in (None, *sides))


def encode(goal):
    """Fixed columns let the same checkpoint see additional subjects and goals."""
    return [goal.relation == "hold", goal.relation == "inside",
            *(goal.subject == name for name in SUBJECTS),
            *(goal.destination == name for name in SIDES)]


def add_trays(spec, w):
    c = w.machine
    for name, sign in zip(TRAYS, (1, -1), strict=True):
        add_fixture(spec, name, [c.center_x, sign*c.pitch], c)


class Sort:
    def __init__(self, env, jaw, base_tag, wall_tag):
        w = env.w
        self.c = c = w.machine
        self.direct = "study" in w.sort
        if self.direct and (w.sort.study != "direction" or w.curriculum.enabled):
            raise ValueError("Use recipe=direction without the color layout curriculum")
        self.goals = direct_goals(("sponge",), SIDES) if self.direct else GOALS
        self.names = [g.destination or g.relation for g in self.goals]
        self.hold_radius = w.sort.hold_radius if self.direct else None
        if (env.n % (2*len(self.goals)) or w.drawer.enabled or c.enabled
                or (w.curriculum.enabled and w.curriculum.easy_start_updates)
                or w.latency.enabled or w.dr.scale or w.dynamics.scale or w.hiwonder.enabled
                or w.workspace.size_jitter or not w.mount.enabled or not w.episode_ticks):
            raise ValueError("Use recipe=sort with six balanced cases and fixed sensors and dynamics")
        # Evaluation always tests both layouts, including early checkpoints.
        self.layout_level = 0. if w.curriculum.enabled and not env.audit else 1.
        self.r = w.sort.reward
        self.jitter = env.q.new_tensor(list(w.sort.xy_jitter))
        self.yaw = w.sort.yaw_jitter
        self.origin = env.q.new_tensor([c.center_x, 0.])
        self.colors = env.q.new_tensor([list(w.sort.tray_rgb) if self.direct else TRAY_COLORS[name]
                                        for name in TRAYS])
        self.rgba = wp.to_torch(env.m.geom_rgba)
        self.trays = []
        for name in TRAYS:
            base = env.model.geom(name+"_base").id
            ids = (env.model.geom_bodyid == env.model.geom_bodyid[base]).nonzero()[0]
            jaw[ids] = wall_tag
            jaw[base] = base_tag
            self.trays.append(torch.as_tensor(ids, device=env.q.device))
        self.bounds = env.q.new_tensor(env.model.geom_size[base, :2]-c.wall)
        if c.pitch < self.bounds[1].item()+c.wall+self.jitter[1].item()+env.half[0].norm().item():
            raise ValueError("Sponge spawn can overlap a tray")
        self.instructions = env.q.new_tensor([
            encode(g) if self.direct else
            [g.relation == "hold", g.relation == "inside", *(g.destination == t for t in TRAYS)]
            for g in self.goals])
        self.destinations = torch.tensor([(-1 if not g.destination else
                                          (SIDES if self.direct else TRAYS).index(g.destination))
                                         for g in self.goals], device=env.q.device)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]

    def reset(self, env):
        # Each pair shares a goal. Flip only the second member of selected
        # pairs, equally often for every instruction, including HOLD.
        case = torch.randperm(env.n, device=env.q.device)
        pairs = env.n // (2*len(self.goals))
        self.flips = 0 if self.direct else round(self.layout_level*pairs)
        self.swap = (case % 2) * (case // (2*len(self.goals)) < self.flips)
        for side, ids in enumerate(self.trays):
            self.rgba[:, ids, :3] = self.colors[self.swap ^ side, None]
        self.instruct(case // 2 % len(self.goals))
        env.xyz[:, :2] = self.origin + torch.empty_like(env.xyz[:, :2]).uniform_(-1, 1)*self.jitter
        env.xyz[:, 2] = env.half[:, 2]
        yaw = (torch.empty_like(env.xyz[:, 0]).uniform_(-self.yaw, self.yaw)+math.pi/2)*.5
        env.sponge[:, 3] = yaw.cos()
        env.sponge[:, 4:6] = 0.
        env.sponge[:, 6] = yaw.sin()
        self.best = torch.zeros_like(yaw)
        self.carried = torch.zeros_like(self.swap, dtype=torch.bool)
        self.picked = torch.zeros_like(self.carried)
        self.wrong = torch.zeros_like(self.carried)
        self.done = torch.zeros_like(self.carried)
        self.rest = torch.zeros_like(self.swap)

    def instruct(self, goal):
        self.goal = goal
        destination = self.destinations[goal]
        self.hold = destination < 0
        self.command = self.instructions[goal]
        self.side = (destination % 2) ^ self.swap
        self.target_y = torch.where(self.hold, 0., (1-2*self.side.float())*self.c.pitch)

    def privileged(self):
        return torch.stack([self.target_y/self.c.pitch, self.carried, self.best,
                            self.rest/self.c.settle_ticks], 1)

    def step(self, env, flags):
        c, r = self.c, self.r
        live = ~self.done
        grip = live & env.grasp & env.free
        high = env.substeps()[2]
        if self.direct:
            # Require a centered hold at each control tick. Passing through
            # lifting height on the way to a tray should not solve HOLD.
            high = high & (env.xyz[:, 1].abs() <= self.hold_radius)
        env.streak, held = hold_progress(env.streak, high, env.required)
        self.picked |= grip & (env.xyz[:, 2] >= env.height)
        # Test the nearest physical tray, then check whether it has the requested color.
        x, y, z = env.xyz.unbind(1)
        offset = torch.stack([x-c.center_x, y.abs()-c.pitch], 1)
        half = footprint(env.sponge[:, 3:], env.half)
        self.carried, _, _, released = placement(
            offset, half, -self.bounds, self.bounds, rim=c.rim, carried=self.carried,
            carrying=grip & (z >= c.base_height+c.rim+env.half[:, 2]),
            on_base=((flags & TRAY_CONTACT) != 0).any(0),
            clear=((flags & FOREIGN_CONTACT) == 0).all(0))
        distance = (env.xyz-env.ee).norm(dim=1)
        speed, spin = self.velocity.split(3, 1)
        at_rest = settled(released, distance, speed.norm(dim=1), spin.norm(dim=1), c)
        self.rest = (self.rest+1)*at_rest
        placed = live & ~self.hold & (self.rest >= c.settle_ticks)
        correct = (y < 0) == self.side
        self.wrong |= placed & ~correct
        won = live & ((self.hold & held) | (placed & correct))
        env.success = env.success | won
        self.done = env.success | self.wrong

        reach = c.reward.reach*torch.exp(-(distance/c.reward.reach_width).square())
        height = ((z-env.base_z)/(env.height-env.base_z)).clamp(0, 1)
        carry = (1-torch.hypot(x-c.center_x, y-self.target_y)/c.pitch).clamp(0, 1)
        progress = reach + r.touch*env.touch + r.grasp*env.grasp + r.lift*grip*height
        progress += c.reward.carry*grip*~self.hold*carry
        landed = released & correct & ~self.hold
        set_down = (c.reward.reach+r.touch+r.grasp+r.lift+c.reward.carry+r.release
                    + (distance/c.withdraw).clamp_max(1))
        progress = torch.where(landed, set_down, progress)
        gain = (progress-self.best).clamp_min(0)*live
        self.best += gain
        return gain + r.complete*won - c.reward.effort*env.actions.square().sum(1)*live

    def metrics(self, env):
        metrics = {}
        if not self.direct:
            metrics["swap_fraction"] = self.swap.float().mean()
        for name, mask in (("left", self.side == 0), ("right", self.side == 1)):
            placement = mask & ~self.hold
            metrics[name+"_success"] = (env.success & placement).sum()/placement.sum()
        if not self.direct:
            original = (self.swap == 0) & ~self.hold
            metrics["original_success"] = (env.success & original).sum()/original.sum()
        if self.flips:
            swapped = (self.swap == 1) & ~self.hold
            metrics["swapped_success"] = (env.success & swapped).sum()/swapped.sum()
        for i, name in enumerate(self.names):
            mask = self.goal == i
            metrics[name+"_success"] = (env.success & mask).sum()/mask.sum()
            metrics[name+"_lift"] = (self.picked & mask).sum()/mask.sum()
        metrics["wrong_tray"] = self.wrong.sum()/(~self.hold).sum()
        metrics["solver_limit"] = (env.overflow != 0).float().mean()
        return metrics
