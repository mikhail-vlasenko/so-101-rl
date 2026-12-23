"""Warp tasks with a shared instruction vocabulary and physical placement rules.

The color study supplies a color goal and hides the layout. Direct instructions
supply a side, with identical tray appearance. Both use goal-independent RGB,
and only the value function and reward have access to target coordinates.
"""
import math
from pathlib import Path

from omegaconf import OmegaConf

import torch
import warp as wp

from src.policy.instruction import SIDES, SUBJECTS, encode, uses_pair
from src.policy.settings import single_cnn
from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.lift import hold_progress
from src.tasks.placement import footprint, placement, settled
from src.workbench.interactions import COMMANDS, Controls, add_controls
from src.workbench.masks import Masks
from src.workbench.objects import Pair
from src.workbench.world import Goal, TRAYS, TRAY_COLORS, add_fixture, add_object

GOALS = (Goal("hold", "sponge"), *(Goal("inside", "sponge", name) for name in TRAYS))


def direct_goals(subjects, sides):
    return tuple(Goal("hold" if side is None else "inside", subject, side)
                 for subject in subjects for side in (None, *sides))


def vocabulary(c):
    """Evaluation goals and allowed training IDs, independent of simulation."""
    if "study" not in c:
        return GOALS, [g.destination or g.relation for g in GOALS], list(range(len(GOALS)))
    if c.study == "direction":
        goals = direct_goals(("sponge",), SIDES)
        return goals, [g.destination or g.relation for g in goals], list(range(len(goals)))
    if c.study not in ("selection", "combined", "composition", "interactions"):
        raise ValueError(f"Unknown Workbench study {c.study}")
    goals = direct_goals(SUBJECTS, SIDES[:1] if c.study == "selection" else SIDES)
    if c.study == "interactions":
        goals += COMMANDS
    names = [g.subject+"_"+(g.destination or g.relation) for g in goals]
    if c.study == "composition":
        if c.holdout not in [name for name, g in zip(names, goals, strict=True) if g.destination]:
            raise ValueError("Choose one held-out object and destination")
    elif c.holdout is not None:
        raise ValueError("Only composition allows excluding a goal")
    return goals, names, [i for i, name in enumerate(names) if name != c.holdout]


def goal_history(w):
    """Reject contaminated transfers, including indirect exposure in earlier stages."""
    goals, _, allowed = vocabulary(w.sort)
    current = {goals[i].subject+"_"+(goals[i].destination or goals[i].relation) for i in allowed}
    if w.init_checkpoint is not None:
        parent = OmegaConf.load(Path(w.init_checkpoint).parent/"config.yaml")
        if "goal_history" in parent:
            current.update(parent.goal_history)
        elif parent.init_checkpoint is None and "sort" in parent and "study" in parent.sort:
            # First direction runs predate saved ancestry and started from scratch.
            current.update(goal_history(parent))
        else:
            raise ValueError("Cannot verify the training goals of this parent")
    if w.sort.study == "composition" and w.sort.holdout in current:
        raise ValueError(f"Parent already trained on {w.sort.holdout}")
    return sorted(current)


def fixtures(c):
    return TRAYS[:1] if "study" in c and c.study == "selection" else TRAYS


def add_trays(spec, w):
    c = w.machine
    for i, name in enumerate(fixtures(w.sort)):
        add_fixture(spec, name, [c.center_x, (1-2*i)*c.pitch], c)
    if uses_pair(w):
        # Until the first reset, keep the brick clear of the pose-bank check.
        add_object(spec, "brick").pos = [1., -1., 1.]
        if w.sort.study == "interactions":
            add_controls(spec, w)


class Sort:
    def __init__(self, env, jaw, base_tag, wall_tag):
        w = env.w
        self.c = c = w.machine
        self.direct = "study" in w.sort
        if self.direct and not uses_pair(w) and w.curriculum.enabled:
            raise ValueError("Identical trays have no layout curriculum")
        self.goals, self.names, self.allowed = vocabulary(w.sort)
        self.training_ids = torch.tensor(self.allowed, device=env.q.device)
        self.gate_keys = [self.names[i]+"_success" for i in self.allowed
                          if self.direct or self.goals[i].destination]
        self.hold_radius = w.sort.hold_radius if self.direct else None
        if (env.n % (2*len(self.allowed)) or w.drawer.enabled or c.enabled
                or (w.curriculum.enabled and w.curriculum.easy_start_updates)
                or w.latency.enabled or w.dr.scale or w.dynamics.scale or w.hiwonder.enabled
                or w.workspace.size_jitter or not w.mount.enabled or not w.episode_ticks):
            raise ValueError("Use balanced pairs for every training goal and fixed sensors and dynamics")
        # Evaluation always tests both layouts, including early checkpoints.
        self.layout_level = 0. if w.curriculum.enabled and not env.audit else 1.
        self.r = w.sort.reward
        self.jitter = env.q.new_tensor(list(w.sort.xy_jitter))
        self.yaw = w.sort.yaw_jitter
        x = w.sort.object_x if "object_x" in w.sort else c.center_x
        self.origin = env.q.new_tensor([x, 0.])
        self.colors = env.q.new_tensor([list(w.sort.tray_rgb) if self.direct else TRAY_COLORS[name]
                                        for name in TRAYS])
        self.rgba = wp.to_torch(env.m.geom_rgba)
        self.trays = []
        for name in fixtures(w.sort):
            base = env.model.geom(name+"_base").id
            ids = (env.model.geom_bodyid == env.model.geom_bodyid[base]).nonzero()[0]
            jaw[ids] = wall_tag
            jaw[base] = base_tag
            self.trays.append(torch.as_tensor(ids, device=env.q.device))
        self.bounds = env.q.new_tensor(env.model.geom_size[base, :2]-c.wall)
        if c.pitch < self.bounds[1].item()+c.wall+self.jitter[1].item()+env.half[0].norm().item():
            raise ValueError("Sponge spawn can overlap a tray")
        self.controls = None
        if self.direct and w.sort.study == "interactions":
            if not 0 <= w.sort.mix_start < w.sort.mix_end <= 1:
                raise ValueError("Expected 0 <= mix_start < mix_end <= 1")
            self.controls = Controls(env, jaw)
            self.drawer_goals = torch.tensor([g.subject == "drawer" for g in self.goals], device=env.q.device)
            self.switch_goals = torch.tensor([g.subject == "switch" for g in self.goals], device=env.q.device)
            self.positive = torch.tensor([g.relation in ("open", "high") for g in self.goals], device=env.q.device)
        self.masks = None
        if w.hiwonder.segmentation_weight and not env.audit:
            if not single_cnn(w):
                raise ValueError("Workbench segmentation requires recipe=recurrent or interactions")
            self.masks = Masks(env.model, w.sort.study, env.q.device)
        self.instructions = env.q.new_tensor([
            encode(g, interactions=self.controls is not None) if self.direct else
            [g.relation == "hold", g.relation == "inside", *(g.destination == t for t in TRAYS)]
            for g in self.goals])
        self.destinations = torch.tensor([(-1 if not g.destination else
                                          (SIDES if self.direct else TRAYS).index(g.destination))
                                         for g in self.goals], device=env.q.device)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]
        self.pair = Pair(env, jaw, self.velocity) if uses_pair(w) else None
        self.brick_goals = torch.tensor([g.subject == "brick" for g in self.goals], device=env.q.device)

    def place_object(self, body, size):
        body[:, :2] = self.origin + torch.empty_like(body[:, :2]).uniform_(-1, 1)*self.jitter
        body[:, 2] = size[:, 2]
        yaw = (torch.empty_like(body[:, 0]).uniform_(-self.yaw, self.yaw)+math.pi/2)*.5
        body[:, 3] = yaw.cos()
        body[:, 4:6] = 0.
        body[:, 6] = yaw.sin()

    def reset(self, env):
        # Each pair shares a goal. Flip only the second member of selected
        # pairs, equally often for every instruction, including HOLD.
        case = torch.randperm(env.n, device=env.q.device)
        pairs = env.n // (2*len(self.allowed))
        # Interactions always balance both slot orders, even in isolated starts.
        self.flips = pairs if self.controls else round(self.layout_level*pairs)
        layout = (case % 2) * (case // (2*len(self.allowed)) < self.flips)
        self.swap = torch.zeros_like(layout) if self.direct else layout
        for side, ids in enumerate(self.trays):
            self.rgba[:, ids, :3] = self.colors[self.swap ^ side, None]
        if self.pair:
            self.pair.place(self, layout)
        else:
            self.place_object(env.sponge, env.half)
        goal = self.training_ids[case // 2 % len(self.allowed)]
        if self.controls:
            self.controls.reset()
            mixed = case // (2*len(self.allowed)) < round(self.layout_level*pairs)
            self.show_sponge = mixed | (~self.brick_goals[goal] & ~self.drawer_goals[goal] & ~self.switch_goals[goal])
            self.show_brick = mixed | self.brick_goals[goal]
            # Preserve the original camera proposal center. Park unused bodies
            # separately on the floor, outside the reachable workspace.
            self.pair.sponge[:, 0].masked_fill_(~self.show_sponge, 2.)
            self.pair.brick[:, 0].masked_fill_(~self.show_brick, 3.)
        self.instruct(env, goal)
        self.best = torch.zeros_like(env.xyz[:, 2])
        self.carried = torch.zeros_like(self.swap, dtype=torch.bool)
        self.picked = torch.zeros_like(self.carried)
        self.wrong = torch.zeros_like(self.carried)
        self.wrong_object = torch.zeros_like(self.carried)
        self.done = torch.zeros_like(self.carried)
        self.rest = torch.zeros_like(self.swap)

    def instruct(self, env, goal):
        if self.pair:
            self.pair.select(env, self.brick_goals[goal])
        self.goal = goal
        destination = self.destinations[goal]
        self.placement = destination >= 0
        self.hold = ~self.placement
        if self.controls:
            self.controls.instruct(self.drawer_goals[goal], self.switch_goals[goal], self.positive[goal])
            self.hold = self.hold & ~self.controls.active
        self.command = self.instructions[goal]
        self.side = (destination % 2) ^ self.swap
        self.target_y = torch.where(~self.placement, 0., (1-2*self.side.float())*self.c.pitch)

    def privileged(self):
        state = torch.stack([self.target_y/self.c.pitch, self.carried, self.best,
                            self.rest/self.c.settle_ticks], 1)
        if self.controls:
            state = torch.cat((state, self.controls.privileged()), 1)
        return state

    def step(self, env, flags):
        c, r = self.c, self.r
        live = ~self.done
        if self.pair:
            self.wrong_object |= live & (self.pair.other_z >= self.pair.wrong_height)
            if self.controls:
                self.wrong_object |= live & self.controls.active & (env.xyz[:, 2] >= self.pair.wrong_height)
            live = live & ~self.wrong_object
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
        self.carried, _, self.supported, self.released = placement(
            offset, half, -self.bounds, self.bounds, rim=c.rim, carried=self.carried,
            carrying=grip & (z >= c.base_height+c.rim+env.half[:, 2]),
            on_base=((flags & TRAY_CONTACT) != 0).any(0),
            clear=((flags & FOREIGN_CONTACT) == 0).all(0))
        distance = (env.xyz-env.ee).norm(dim=1)
        speed, spin = (self.pair.velocity if self.pair else self.velocity).split(3, 1)
        at_rest = settled(self.released, distance, speed.norm(dim=1), spin.norm(dim=1), c)
        if self.controls:
            fixture_gain, fixture_won = self.controls.step(env, flags, self)
        self.rest = torch.where(self.placement, (self.rest+1)*at_rest, self.rest)
        placed = live & self.placement & (self.rest >= c.settle_ticks)
        correct = (y < 0) == self.side
        self.wrong |= placed & ~correct
        won = live & ((self.hold & held) | (placed & correct))
        if self.controls:
            won |= live & fixture_won
        env.success = env.success | won
        self.done = env.success | self.wrong | self.wrong_object

        reach = c.reward.reach*torch.exp(-(distance/c.reward.reach_width).square())
        height = ((z-env.base_z)/(env.height-env.base_z)).clamp(0, 1)
        carry = (1-torch.hypot(x-c.center_x, y-self.target_y)/c.pitch).clamp(0, 1)
        progress = reach + r.touch*env.touch + r.grasp*env.grasp + r.lift*grip*height
        progress += c.reward.carry*grip*self.placement*carry
        landed = self.released & correct & self.placement
        set_down = (c.reward.reach+r.touch+r.grasp+r.lift+c.reward.carry+r.release
                    + (distance/c.withdraw).clamp_max(1))
        progress = torch.where(landed, set_down, progress)
        if self.controls:
            progress = torch.where(self.controls.active, fixture_gain, progress)
        gain = (progress-self.best).clamp_min(0)*live
        self.best += gain
        return gain + r.complete*won - c.reward.effort*env.actions.square().sum(1)*live

    def metrics(self, env):
        metrics = {}
        layout = self.pair.order if self.pair else self.swap
        if self.pair or not self.direct:
            metrics["swap_fraction"] = layout.float().mean()
        if self.pair:
            metrics["wrong_object"] = self.wrong_object.float().mean()
            metrics["hold_success"] = (env.success & self.hold).sum()/self.hold.sum()
        for i, name in enumerate(SIDES[:len(self.trays)]):
            placement = (self.side == i) & self.placement
            metrics[name+"_success"] = (env.success & placement).sum()/placement.sum()
        if self.pair or not self.direct:
            original = (layout == 0) & self.placement
            metrics["original_success"] = (env.success & original).sum()/original.sum()
            if self.flips:
                swapped = (layout == 1) & self.placement
                metrics["swapped_success"] = (env.success & swapped).sum()/swapped.sum()
        for i in self.allowed:
            name = self.names[i]
            mask = self.goal == i
            metrics[name+"_success"] = (env.success & mask).sum()/mask.sum()
            if self.goals[i].subject in SUBJECTS:
                metrics[name+"_lift"] = (self.picked & mask).sum()/mask.sum()
            else:
                metrics[name+"_touch"] = (self.controls.touched & mask).sum()/mask.sum()
        metrics["wrong_tray"] = self.wrong.sum()/self.placement.sum()
        metrics["solver_limit"] = (env.overflow != 0).float().mean()
        return metrics
