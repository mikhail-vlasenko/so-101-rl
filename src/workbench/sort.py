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

from src.policy.instruction import SIDES, SUBJECTS, encode_goals, uses_controls, uses_pair
from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.lift import hold_progress
from src.tasks.placement import footprint, placement, settled
from src.workbench.chains import atomic_vocabulary, resolve_chains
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
    if c.study == "chains":
        if c.get("holdout") is not None:
            raise ValueError("Chains study does not support holdout exclusion")
        chains, names = resolve_chains(c.get("chains"))
        return chains, names, list(range(len(chains)))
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
    goals, names, allowed = vocabulary(w.sort)
    current = {names[i] for i in allowed}
    if w.init_checkpoint is not None:
        parent = OmegaConf.load(Path(w.init_checkpoint).parent/"config.yaml")
        if "goal_history" not in parent:
            raise ValueError("Cannot verify the training goals of this parent")
        current.update(parent.goal_history)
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
        if uses_controls(w):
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
        self.is_chain = self.direct and w.sort.study == "chains"
        self.sparse_chain = bool(w.sort.get("sparse_chain", self.is_chain))
        self.switch_prob = float(w.sort.get("switch_prob", 0.0))
        self.switch_pre_prob = float(w.sort.get("switch_pre_prob", 0.5))
        switch_ticks = w.sort.get("switch_ticks", [25, 90])
        self.switch_min_ticks, self.switch_max_ticks = int(switch_ticks[0]), int(switch_ticks[1])
        if not 0.0 <= self.switch_prob <= 1.0 or not 0.0 <= self.switch_pre_prob <= 1.0:
            raise ValueError("Switch probabilities must lie in [0, 1]")
        if self.switch_prob > 0:
            if self.is_chain or len(self.allowed) < 2:
                raise ValueError("In-episode prompt switching requires at least two atomic goals")
            if not 1 <= self.switch_min_ticks <= self.switch_max_ticks < env.limit:
                raise ValueError("switch_ticks must fit strictly inside the episode horizon")
        if uses_controls(w):
            if not self.is_chain and not 0 <= w.sort.mix_start < w.sort.mix_end <= 1:
                raise ValueError("Expected 0 <= mix_start < mix_end <= 1")
            self.controls = Controls(env, jaw)
        self.atomic_goals = (
            atomic_vocabulary(direct_goals, SUBJECTS, SIDES) if self.is_chain else self.goals
        )
        if self.controls is not None:
            self.drawer_goals = torch.tensor([g.subject == "drawer" for g in self.atomic_goals], device=env.q.device)
            self.switch_goals = torch.tensor([g.subject == "switch" for g in self.atomic_goals], device=env.q.device)
            self.positive = torch.tensor([g.relation in ("open", "high") for g in self.atomic_goals], device=env.q.device)
        if self.is_chain:
            lookup = {g: i for i, g in enumerate(self.atomic_goals)}
            max_stages = max(len(chain) for chain in self.goals)
            table = [[lookup[chain[min(k, len(chain)-1)]] for k in range(max_stages)] for chain in self.goals]
            self.chain_atomic = torch.tensor(table, dtype=torch.long, device=env.q.device)
            self.chain_lengths = torch.tensor([len(chain) for chain in self.goals], dtype=torch.long, device=env.q.device)
        self.masks = None
        if w.hiwonder.segmentation_weight and not env.audit:
            self.masks = Masks(env.model, w.sort, env.q.device)
        goal_encoder = w.sort.get("goal_encoder", "bits")
        self.instructions = encode_goals(
            self.goals, mode=goal_encoder, direct=self.direct,
            interactions=self.controls is not None, trays=TRAYS,
        ).to(device=env.q.device, dtype=env.q.dtype)
        self.destinations = torch.tensor([(-1 if not g.destination else
                                          (SIDES if self.direct else TRAYS).index(g.destination))
                                         for g in self.atomic_goals], device=env.q.device)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]
        self.pair = Pair(env, jaw, self.velocity) if uses_pair(w) else None
        self.brick_goals = torch.tensor([g.subject == "brick" for g in self.atomic_goals], device=env.q.device)
        self.atomic_names = [g.subject+"_"+(g.destination or g.relation) for g in self.atomic_goals]
        self.atomic_index = {name: i for i, name in enumerate(self.atomic_names)}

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
        self.episode_group = goal.clone()
        self.switch_pending = torch.zeros_like(goal, dtype=torch.bool)
        self.switched = torch.zeros_like(goal, dtype=torch.bool)
        self.post_switched = torch.zeros_like(goal, dtype=torch.bool)
        self.switch_at = torch.zeros_like(goal)
        self.next_goal = goal.clone()
        if self.switch_prob > 0 and not env.audit:
            self.switch_pending = torch.rand(env.n, device=env.q.device) < self.switch_prob
            # Uniformly sample a distinct second goal from allowed atomic goals.
            offset = torch.randint(1, len(self.allowed), (env.n,), device=env.q.device)
            pos = (case // 2) % len(self.allowed)
            self.next_goal = self.training_ids[(pos + offset) % len(self.allowed)]
            pre = torch.rand(env.n, device=env.q.device) < self.switch_pre_prob
            ticks = torch.randint(
                self.switch_min_ticks, self.switch_max_ticks + 1, (env.n,), device=env.q.device)
            self.switch_at = torch.where(self.switch_pending & pre, ticks, torch.zeros_like(ticks))
        if self.controls:
            self.controls.reset(zero=self.is_chain)
            if self.is_chain:
                self.show_sponge = torch.ones_like(goal, dtype=torch.bool)
                self.show_brick = torch.ones_like(goal, dtype=torch.bool)
            else:
                mixed = (case // (2*len(self.allowed)) < round(self.layout_level*pairs)) | self.switch_pending
                self.show_sponge = mixed | (~self.brick_goals[goal] & ~self.drawer_goals[goal] & ~self.switch_goals[goal])
                self.show_brick = mixed | self.brick_goals[goal]
                # Preserve the original camera proposal center. Park unused bodies
                # separately on the floor, outside the reachable workspace.
                self.pair.sponge[:, 0].masked_fill_(~self.show_sponge, 2.)
                self.pair.brick[:, 0].masked_fill_(~self.show_brick, 3.)
                if self.switch_prob > 0 and not env.audit:
                    # Ensure fixture switches require real motion when goal 1 is on a different device.
                    d_open = self.atomic_index["drawer_open"]
                    d_close = self.atomic_index["drawer_close"]
                    s_high = self.atomic_index["switch_high"]
                    s_low = self.atomic_index["switch_low"]
                    drawer_is_open = self.controls.drawer.position >= self.controls.drawer.travel * 0.5
                    switch_is_high = self.controls.z >= 0.025
                    self.next_goal = torch.where(
                        self.switch_pending & ~self.drawer_goals[goal] & ((self.next_goal == d_open) | (self.next_goal == d_close)),
                        torch.where(drawer_is_open, d_close, d_open), self.next_goal)
                    self.next_goal = torch.where(
                        self.switch_pending & ~self.switch_goals[goal] & ((self.next_goal == s_high) | (self.next_goal == s_low)),
                        torch.where(switch_is_high, s_low, s_high), self.next_goal)
        self.instruct(env, goal)
        self.best = torch.zeros_like(env.xyz[:, 2])
        self.carried = torch.zeros_like(self.swap, dtype=torch.bool)
        self.released = torch.zeros_like(self.carried)
        self.picked = torch.zeros_like(self.carried)
        self.wrong = torch.zeros_like(self.carried)
        self.wrong_object = torch.zeros_like(self.carried)
        self.done = torch.zeros_like(self.carried)
        self.rest = torch.zeros_like(self.swap)

    def _sync_active(self, env, active, *, move_fixtures, reset_mask=None):
        if self.pair:
            self.pair.select(env, self.brick_goals[active])
        self.active_atomic = active
        destination = self.destinations[active]
        self.placement = destination >= 0
        self.hold = ~self.placement
        if self.controls:
            d, s, pos = self.drawer_goals[active], self.switch_goals[active], self.positive[active]
            if move_fixtures:
                self.controls.instruct(d, s, pos)
            else:
                self.controls.activate(d, s, pos, reset_mask=reset_mask)
            self.hold = self.hold & ~self.controls.active
        self.side = (destination % 2) ^ self.swap
        self.target_y = torch.where(~self.placement, 0., (1-2*self.side.float())*self.c.pitch)

    def instruct(self, env, goal):
        self.goal = goal
        self.command = self.instructions[goal]
        if self.is_chain:
            self.chain_stage = torch.zeros_like(goal)
            self.max_stage = torch.zeros_like(goal)
            active = self.chain_atomic[goal, self.chain_stage]
            self._sync_active(env, active, move_fixtures=False)
        else:
            self._sync_active(env, goal, move_fixtures=True)

    def done_target(self, env):
        """Causal completion supervision target for the currently active task."""
        unit = env.required // env.w.hold_ticks
        at_goal = torch.where(self.hold, env.streak >= unit, self.rest >= 1)
        if self.is_chain:
            is_final = self.chain_stage >= (self.chain_lengths[self.goal] - 1)
            return env.success | (is_final & at_goal)
        return env.success | at_goal

    def privileged(self):
        state = torch.stack([self.target_y/self.c.pitch, self.carried, self.best,
                            self.rest/self.c.settle_ticks], 1)
        if self.controls:
            state = torch.cat((state, self.controls.privileged()), 1)
        return state

    def physics_state(self):
        """Clean, goal-independent tabletop physical state for training-only curiosity."""
        parts = []
        if self.pair:
            parts.extend([
                self.pair.sponge[:, :3]*5, self.pair.sponge[:, 3:],
                self.pair.brick[:, :3]*5, self.pair.brick[:, 3:],
            ])
        if self.controls:
            d = self.controls.drawer
            parts.append(torch.stack([
                d.position/d.travel, d.velocity,
                self.controls.z/0.05, self.controls.speed,
            ], 1))
        return torch.cat(parts, 1) if parts else None

    def step(self, env, flags):
        c, r = self.c, self.r
        live = ~self.done
        if self.pair and not self.is_chain:
            check_wrong = live & ~self.switched
            self.wrong_object |= check_wrong & (self.pair.other_z >= self.pair.wrong_height)
            if self.controls:
                self.wrong_object |= check_wrong & self.controls.active & (env.xyz[:, 2] >= self.pair.wrong_height)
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
        if not self.is_chain:
            self.wrong |= placed & ~correct
        stage_won = live & ((self.hold & held) | (placed & correct))
        if self.controls:
            stage_won |= live & fixture_won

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

        if self.is_chain:
            is_final = self.chain_stage >= (self.chain_lengths[self.goal] - 1)
            advance = stage_won & ~is_final
            won = stage_won & is_final
            env.success = env.success | won
            self.done = env.success
            if advance.any():
                self.chain_stage = torch.where(advance, self.chain_stage + 1, self.chain_stage)
                self.max_stage = torch.maximum(self.max_stage, self.chain_stage)
                self.best = self.best.masked_fill(advance, 0.)
                self.rest = self.rest.masked_fill(advance, 0)
                env.streak = env.streak.masked_fill(advance, 0)
                self.carried = self.carried & ~advance
                self.released = self.released & ~advance
                active = self.chain_atomic[self.goal, self.chain_stage]
                self._sync_active(env, active, move_fixtures=False, reset_mask=advance)
            dense = torch.zeros_like(gain) if self.sparse_chain else gain
            return dense + r.complete*won - c.reward.effort*env.actions.square().sum(1)*live

        failed = self.wrong | self.wrong_object
        if self.switch_prob > 0:
            post_switch = self.switch_pending & (self.switch_at == 0) & stage_won & ~failed
            pre_switch = self.switch_pending & (self.switch_at > 0) & (env.tick >= self.switch_at) & ~stage_won & ~failed
            do_switch = post_switch | pre_switch
        else:
            post_switch = do_switch = torch.zeros_like(stage_won)
        won = stage_won & ~post_switch
        env.success = env.success | won
        self.done = env.success | failed
        reward = gain + r.complete*(won | post_switch) - c.reward.effort*env.actions.square().sum(1)*live
        if do_switch.any():
            self.goal = torch.where(do_switch, self.next_goal, self.goal)
            self.command = self.instructions[self.goal]
            self.switch_pending = self.switch_pending & ~do_switch
            self.switched = self.switched | do_switch
            self.post_switched = self.post_switched | post_switch
            self.best = self.best.masked_fill(do_switch, 0.)
            self.rest = self.rest.masked_fill(do_switch, 0)
            env.streak = env.streak.masked_fill(do_switch, 0)
            self.carried = self.carried & ~do_switch
            self.released = self.released & ~do_switch
            self._sync_active(env, self.goal, move_fixtures=False, reset_mask=do_switch)
        return reward

    def metrics(self, env):
        metrics = {}
        layout = self.pair.order if self.pair else self.swap
        if self.pair or not self.direct:
            metrics["swap_fraction"] = layout.float().mean()
        if self.is_chain:
            metrics["chain_stage1"] = (self.max_stage >= 1).float().mean()
            if (self.chain_lengths >= 3).any():
                three = self.chain_lengths[self.goal] >= 3
                metrics["chain_stage2"] = ((self.max_stage >= 2) & three).sum()/three.sum().clamp_min(1)
            for i in self.allowed:
                mask = self.goal == i
                metrics[self.names[i]+"_success"] = (env.success & mask).sum()/mask.sum()
            metrics["solver_limit"] = (env.overflow != 0).float().mean()
            return metrics
        if self.pair:
            metrics["wrong_object"] = self.wrong_object.float().mean()
            if self.hold.any():
                metrics["hold_success"] = (env.success & self.hold).sum()/self.hold.sum()
        for i, name in enumerate(SIDES[:len(self.trays)]):
            placement = (self.side == i) & self.placement
            if placement.any():
                metrics[name+"_success"] = (env.success & placement).sum()/placement.sum()
        if self.pair or not self.direct:
            original = (layout == 0) & self.placement
            if original.any():
                metrics["original_success"] = (env.success & original).sum()/original.sum()
            if self.flips:
                swapped = (layout == 1) & self.placement
                if swapped.any():
                    metrics["swapped_success"] = (env.success & swapped).sum()/swapped.sum()
        for i in self.allowed:
            name = self.names[i]
            mask = self.episode_group == i
            if mask.any():
                metrics[name+"_success"] = (env.success & mask).sum()/mask.sum()
                if self.goals[i].subject in SUBJECTS:
                    metrics[name+"_lift"] = (self.picked & mask).sum()/mask.sum()
                else:
                    metrics[name+"_touch"] = (self.controls.touched & mask).sum()/mask.sum()
        if self.switch_prob > 0:
            metrics["switch_rate"] = self.switched.float().mean()
            if self.switched.any():
                metrics["switch_success"] = (env.success & self.switched).sum()/self.switched.sum()
            if self.post_switched.any():
                metrics["post_switch_success"] = (env.success & self.post_switched).sum()/self.post_switched.sum()
        if self.placement.any():
            metrics["wrong_tray"] = self.wrong.sum()/self.placement.sum()
        metrics["solver_limit"] = (env.overflow != 0).float().mean()
        return metrics
