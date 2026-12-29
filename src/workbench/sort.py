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

from src.policy.instruction import (SIDES, SUBJECTS, TABLETOP, instruction_bank,
                                    uses_controls, uses_pair)
from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.lift import hold_progress
from src.tasks.placement import footprint, placement, settled
from src.workbench.chains import CHAINS, atomic_vocabulary
from src.workbench.interactions import TRAVEL, Controls, add_controls
from src.workbench.layouts import TAP_LIMIT
from src.workbench.masks import Masks
from src.workbench.objects import Objects
from src.workbench.vocabulary import GOALS, direct_goals, goal_vectors, vocabulary
from src.workbench.world import TRAYS, TRAY_COLORS, add_fixture, add_object


def goal_history(w):
    """Reject contaminated transfers, including indirect exposure in earlier stages."""
    _, names, allowed = vocabulary(w.sort)
    current = {names[i] for i in allowed}
    if w.init_checkpoint is not None:
        parent = OmegaConf.load(Path(w.init_checkpoint).parent/"config.yaml")
        if "goal_history" not in parent:
            raise ValueError("Cannot verify the training goals of this parent")
        current.update(parent.goal_history)
    # Older parents stored only chain names. Their placement bindings also
    # count as exposure when selecting a compositional holdout.
    for key in current.intersection(CHAINS):
        current.update(g.subject+"_"+(g.destination or g.relation) for g in CHAINS[key])
    if w.sort.study in ("composition", "tabletop") and w.sort.holdout in current:
        raise ValueError(f"Parent already trained on {w.sort.holdout}")
    return sorted(current)


def fixtures(c):
    return TRAYS[:1] if "study" in c and c.study == "selection" else TRAYS


def task_type(goal):
    """Pool object and destination variants, keeping loaded drops separate."""
    if isinstance(goal, tuple):
        return "chain"
    if goal.subject in ("drawer", "switch"):
        return goal.subject
    return "place" if goal.relation == "inside" else goal.relation


def add_trays(spec, w):
    c = w.machine
    for i, name in enumerate(fixtures(w.sort)):
        add_fixture(spec, name, [c.center_x, (1-2*i)*c.pitch], c)
        if w.sort.get("study") == "tabletop":
            spec.body(name).mocap = True
    if uses_pair(w):
        # Park the extra bodies clear of the arm pose bank until the first reset.
        subjects = TABLETOP if w.sort.study == "tabletop" else SUBJECTS
        for i, name in enumerate(subjects[1:]):
            add_object(spec, name).pos = [1.+i, -1., 1.]
        if uses_controls(w):
            add_controls(spec, w)


class Sort:
    def __init__(self, env, jaw, base_tag, wall_tag):
        w = env.w
        self.c = c = w.machine
        if c.reward.set_down < 0:
            raise ValueError("set_down reward must be nonnegative")
        self.direct = "study" in w.sort
        if self.direct and not uses_pair(w) and w.curriculum.enabled:
            raise ValueError("Identical trays have no layout curriculum")
        self.goals, self.names, self.allowed = vocabulary(w.sort)
        self.training_ids = torch.tensor(self.allowed, device=env.q.device)
        self.gate_keys = [self.names[i]+"_success" for i in self.allowed
                          if self.direct or self.goals[i].destination]
        self.hold_radius = w.sort.hold_radius if self.direct else None
        if (env.n % (2*len(self.allowed)) or w.drawer.enabled or c.enabled
                or w.latency.enabled or w.dr.scale or w.dynamics.scale or w.hiwonder.enabled
                or w.workspace.size_jitter or not w.mount.enabled or not w.episode_ticks):
            raise ValueError("Use balanced pairs for every training goal and fixed sensors and dynamics")
        # Evaluation always tests both layouts, including early checkpoints.
        self.layout_level = 0. if w.curriculum.enabled and not env.audit else 1.
        self.goal_mix_levels = None
        self.mix_gated = bool(w.sort.get("mix_gated", False))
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
        self.centers = env.q.new_tensor([[c.center_x, c.pitch], [c.center_x, -c.pitch]]).expand(env.n, -1, -1)
        self.bounds = env.q.new_tensor(env.model.geom_size[base, :2]-c.wall)
        if c.pitch < self.bounds[1].item()+c.wall+self.jitter[1].item()+env.half[0].norm().item():
            raise ValueError("Sponge spawn can overlap a tray")
        self.controls = None
        self.is_chain = self.direct and w.sort.study == "chains"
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
        self.adaptive_sampling = bool(w.sort.get("adaptive_sampling", False))
        self.adaptive_min_share = float(w.sort.get("adaptive_min_share", 0.25))
        self.adaptive_window = int(w.sort.get("adaptive_window", 10))
        if not 0.0 < self.adaptive_min_share <= 1.0 or self.adaptive_window < 1:
            raise ValueError("adaptive_min_share must lie in (0, 1] and adaptive_window >= 1")
        self.loaded_drop = bool(w.sort.get("loaded_drop", False))
        self.loaded_bank = None
        if self.adaptive_sampling:
            self.adaptive_history = torch.zeros(
                (len(self.allowed), self.adaptive_window), device=env.q.device)
            self.adaptive_counts = torch.zeros(
                len(self.allowed), dtype=torch.long, device=env.q.device)
            self.pair_counts = torch.full(
                (len(self.allowed),), env.n // (2*len(self.allowed)),
                dtype=torch.long, device=env.q.device)
        if uses_controls(w):
            if not self.is_chain and not 0 <= w.sort.mix_start < w.sort.mix_end <= 1:
                raise ValueError("Expected 0 <= mix_start < mix_end <= 1")
            self.controls = Controls(env, jaw)
        if self.mix_gated and (self.controls is None or self.is_chain):
            raise ValueError("mix_gated requires non-chain interactions controls")
        self.mix_gate_keys = [] if self.is_chain else [
            (self.names[i], self.names[i] + ("_lift" if self.goals[i].relation in ("hold", "inside") else "_success"))
            for i in self.allowed
        ]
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
        if w.sort.get("everyday", False):
            bank = instruction_bank(self.goals, w.sort.get("goal_encoder", "bits"), audit=env.audit)
        else:
            bank = goal_vectors(w, self.goals)[:, None]
        self.instructions = bank.to(device=env.q.device, dtype=env.q.dtype)
        self.destinations = torch.tensor([(-1 if not g.destination else
                                          (SIDES if self.direct else TRAYS).index(g.destination))
                                         for g in self.atomic_goals], device=env.q.device)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]
        self.pair = Objects(env, jaw, self.velocity) if uses_pair(w) else None
        if self.pair:
            ids = {name: i for i, name in enumerate(self.pair.names)}
            self.objects = self.training_ids.new_tensor([
                0 if g.subject in ("drawer", "switch", "drop") else ids[g.subject] for g in self.atomic_goals])
        self.touch_goals = torch.tensor([g.relation == "touch" for g in self.atomic_goals], device=env.q.device)
        self.drop_goals = torch.tensor([g.relation == "drop" for g in self.atomic_goals], device=env.q.device)
        self.atomic_names = [g.subject+"_"+(g.destination or g.relation) for g in self.atomic_goals]
        self.atomic_index = {name: i for i, name in enumerate(self.atomic_names)}
        if self.loaded_drop:
            import numpy as np
            from src.workbench.loaded import LoadedBank
            seed = (w.eval_seed if env.audit else w.seed) + 70_000
            self.loaded_bank = LoadedBank(env, self, np.random.default_rng(seed))

    def place_object(self, body, size):
        body[:, :2] = self.origin + torch.empty_like(body[:, :2]).uniform_(-1, 1)*self.jitter
        body[:, 2] = size[:, 2]
        yaw = (torch.empty_like(body[:, 0]).uniform_(-self.yaw, self.yaw)+math.pi/2)*.5
        body[:, 3] = yaw.cos()
        body[:, 4:6] = 0.
        body[:, 6] = yaw.sin()

    def _pair_counts(self, n):
        """Allocate reset pairs across allowed goals by rolling failure rate."""
        total_pairs = n // 2
        num_goals = len(self.allowed)
        uniform_pairs = total_pairs // num_goals
        min_pairs = max(1, round(self.adaptive_min_share * uniform_pairs))
        extra_pairs = total_pairs - num_goals * min_pairs
        if extra_pairs == 0 or not (self.adaptive_counts > 0).any():
            return torch.full((num_goals,), uniform_pairs, dtype=torch.long, device=self.training_ids.device)
        seen = self.adaptive_counts.clamp(max=self.adaptive_window)
        sr = torch.where(seen > 0, self.adaptive_history.sum(1) / seen.clamp_min(1), 0.0)
        weights = (1.0 - sr).clamp_min(0.0)
        if weights.sum() <= 0:
            weights = torch.ones_like(weights)
        probs = weights / weights.sum()
        quotas = probs * extra_pairs
        floors = quotas.floor().long()
        remainder = int(extra_pairs - floors.sum().item())
        if remainder > 0:
            order = torch.argsort(quotas - floors.float(), descending=True, stable=True)
            floors[order[:remainder]] += 1
        return floors + min_pairs

    def observe(self, env):
        """Update rolling per-goal success rates for adaptive reset sampling."""
        if not self.adaptive_sampling or env.audit:
            return
        dev = self.training_ids.device
        num_all = len(self.goals)
        wins = env.success.to(dtype=self.adaptive_history.dtype)
        clean = (~self.switched).to(dtype=self.adaptive_history.dtype)
        clean_wins = torch.zeros(num_all, dtype=wins.dtype, device=dev).scatter_add_(0, self.goal, wins * clean)
        clean_cnt = torch.zeros(num_all, dtype=wins.dtype, device=dev).scatter_add_(0, self.goal, clean)
        all_wins = torch.zeros(num_all, dtype=wins.dtype, device=dev).scatter_add_(0, self.goal, wins)
        all_cnt = torch.zeros(num_all, dtype=wins.dtype, device=dev).scatter_add_(0, self.goal, torch.ones_like(wins))
        # Prefer unswitched starts so mid-episode switches do not skew base goal rates.
        c_wins = clean_wins[self.training_ids]
        c_cnt = clean_cnt[self.training_ids]
        a_wins = all_wins[self.training_ids]
        a_cnt = all_cnt[self.training_ids]
        use_clean = c_cnt > 0
        counts = torch.where(use_clean, c_cnt, a_cnt)
        present = counts > 0
        rates = torch.where(use_clean, c_wins, a_wins) / counts.clamp_min(1)
        slots = self.adaptive_counts % self.adaptive_window
        rows = torch.arange(len(self.allowed), device=dev)
        self.adaptive_history[rows, slots] = torch.where(present, rates, self.adaptive_history[rows, slots])
        self.adaptive_counts += present.long()

    def reset(self, env):
        # Each pair shares a goal. Flip only the second member of selected
        # pairs, equally often for every instruction, including HOLD.
        case = torch.randperm(env.n, device=env.q.device)
        if self.adaptive_sampling and not env.audit:
            pair_counts = self._pair_counts(env.n)
            self.pair_counts = pair_counts
            dev = env.q.device
            total_pairs = env.n // 2
            pair_goal_pos = torch.repeat_interleave(
                torch.arange(len(self.allowed), device=dev), pair_counts)
            offsets = pair_counts.cumsum(0) - pair_counts
            pair_rank = torch.arange(total_pairs, device=dev) - offsets[pair_goal_pos]
            pair_flips = pair_counts if self.controls else (self.layout_level * pair_counts.float()).round().long()
            mix_levels = self.goal_mix_levels if self.goal_mix_levels is not None else self.layout_level
            pair_mixed = (mix_levels * pair_counts.float()).round().long()
            pair_id = case // 2
            goal_pos = pair_goal_pos[pair_id]
            rank = pair_rank[pair_id]
            self.flips = int(pair_flips.sum().item())
            layout = (case % 2) * (rank < pair_flips[goal_pos]).long()
            mixed_base = rank < pair_mixed[goal_pos]
        else:
            pairs = env.n // (2*len(self.allowed))
            # Interactions always balance both slot orders, even in isolated starts.
            self.flips = pairs if self.controls else round(self.layout_level*pairs)
            layout = (case % 2) * (case // (2*len(self.allowed)) < self.flips)
            goal_pos = (case // 2) % len(self.allowed)
            if self.goal_mix_levels is not None:
                pair_mixed = (self.goal_mix_levels * pairs).round().long()
                mixed_base = (case // (2*len(self.allowed))) < pair_mixed[goal_pos]
            else:
                mixed_base = case // (2*len(self.allowed)) < round(self.layout_level*pairs)
        self.swap = torch.zeros_like(layout) if self.direct else layout
        for side, ids in enumerate(self.trays):
            self.rgba[:, ids, :3] = self.colors[self.swap ^ side, None]
        if self.pair:
            self.pair.place(self, layout)
        else:
            self.place_object(env.sponge, env.half)
        self.drop_object = layout.clone()
        goal = self.training_ids[goal_pos]
        self.initial_goal = goal.clone()
        self.switch_pending = torch.zeros_like(goal, dtype=torch.bool)
        self.switched = torch.zeros_like(goal, dtype=torch.bool)
        self.post_switched = torch.zeros_like(goal, dtype=torch.bool)
        self.switch_at = torch.zeros_like(goal)
        self.next_goal = goal.clone()
        if self.switch_prob > 0 and not env.audit:
            self.switch_pending = (torch.rand(env.n, device=env.q.device) < self.switch_prob) & ~self.drop_goals[goal]
            # Uniformly sample a distinct second goal from allowed atomic goals.
            offset = torch.randint(1, len(self.allowed), (env.n,), device=env.q.device)
            self.next_goal = self.training_ids[(goal_pos + offset) % len(self.allowed)]
            pre = torch.rand(env.n, device=env.q.device) < self.switch_pre_prob
            ticks = torch.randint(
                self.switch_min_ticks, self.switch_max_ticks + 1, (env.n,), device=env.q.device)
            self.switch_at = torch.where(self.switch_pending & pre, ticks, torch.zeros_like(ticks))
        if self.controls:
            self.controls.reset(zero=self.is_chain)
            if self.is_chain or self.pair.expanded:
                self.show_sponge = torch.ones_like(goal, dtype=torch.bool)
                self.show_brick = torch.ones_like(goal, dtype=torch.bool)
            else:
                mixed = mixed_base | self.switch_pending
                active_obj = torch.where(self.drop_goals[goal], self.drop_object, self.objects[goal])
                self.show_sponge = mixed | ((active_obj == 0) & ~self.drawer_goals[goal] & ~self.switch_goals[goal])
                self.show_brick = mixed | (active_obj == 1)
                # Preserve the original camera proposal center. Park unused bodies
                # separately on the floor, outside the reachable workspace.
                self.pair.sponge[:, 0].masked_fill_(~self.show_sponge, 2.)
                self.pair.brick[:, 0].masked_fill_(~self.show_brick, 3.)
        if self.pair:
            self.inherited = torch.zeros(
                (env.n, len(self.pair.names)), dtype=torch.bool, device=env.q.device)
        self.best = torch.zeros(env.n, device=env.q.device, dtype=env.q.dtype)
        self.carried = torch.zeros_like(self.swap, dtype=torch.bool)
        self.released = torch.zeros_like(self.carried)
        self.picked = torch.zeros_like(self.carried)
        self.wrong = torch.zeros_like(self.carried)
        self.wrong_object = torch.zeros_like(self.carried)
        self.done = torch.zeros_like(self.carried)
        self.rest = torch.zeros_like(self.swap)
        self.tapped = torch.zeros_like(self.carried)
        self.initial_touched = torch.zeros_like(self.carried)
        self.carry_side = torch.zeros_like(self.swap)
        self.loaded_place = torch.zeros_like(self.carried)
        self.instruct(env, goal)

    def _pre_setdown(self):
        return self.c.reward.reach + self.r.touch + self.r.grasp + self.r.lift + self.c.reward.carry

    def _low_progress(self, z, half_z):
        tray_z = self.c.base_height + half_z
        return self.c.lift_height / (self.c.lift_height + (z - tray_z).clamp_min(0))

    def apply_loaded(self, env, q, raw, *, force=False):
        if self.loaded_bank is None or (env.audit and not force):
            return q, raw
        q, raw = self.loaded_bank.apply(env, self, q, raw)
        if self.c.reward.set_down and self.loaded_place.any():
            low = self._low_progress(env.xyz[:, 2], env.half[:, 2])
            credit = self._pre_setdown() + self.c.reward.set_down * low
            self.best = torch.where(self.loaded_place, torch.maximum(self.best, credit), self.best)
        return q, raw

    def _sync_active(self, env, active, *, move_fixtures, reset_mask=None):
        if self.pair:
            obj = torch.where(self.drop_goals[active], self.drop_object, self.objects[active])
            self.pair.select(env, obj)
        if self.pair and self.pair.expanded:
            if reset_mask is None:
                self.source = env.xyz[:, :2].clone()
                self.bad_tap = torch.zeros_like(self.swap, dtype=torch.bool)
            else:
                self.source = torch.where(reset_mask[:, None], env.xyz[:, :2], self.source)
        self.active_atomic = active
        destination = self.destinations[active]
        self.placement = destination >= 0
        self.tap = self.touch_goals[active]
        self.hold = ~self.placement & ~self.tap
        if self.controls:
            d, s, pos = self.drawer_goals[active], self.switch_goals[active], self.positive[active]
            if move_fixtures:
                self.controls.instruct(d, s, pos)
            else:
                self.controls.activate(d, s, pos, reset_mask=reset_mask)
            self.hold = self.hold & ~self.controls.active
        self.side = (destination % 2) ^ self.swap
        center = self.centers.gather(1, self.side[:, None, None].expand(-1, 1, 2))[:, 0]
        self.target_y = torch.where(self.placement, center[:, 1], 0.)
        self.target_x = center[:, 0]

    def _command(self, goal):
        if self.instructions.size(1) == 1:
            return self.instructions[goal, 0]
        wording = torch.randint(self.instructions.size(1), goal.shape, device=goal.device)
        return self.instructions[goal, wording]

    def _handoff(self):
        """Use the live endpoints, even when the first request moved a device."""
        if not self.controls:
            return self.next_goal
        d = self.controls.drawer
        drawer = torch.where(d.position >= d.travel/2, self.atomic_index["drawer_close"],
                             self.atomic_index["drawer_open"])
        switch = torch.where(self.controls.z >= TRAVEL/2, self.atomic_index["switch_low"],
                             self.atomic_index["switch_high"])
        # An early reversal before halfway could repeat the first command.
        # In that case ask for the other device, still starting on its far half.
        candidate = torch.where(self.drawer_goals[self.next_goal], drawer, self.next_goal)
        candidate = torch.where(self.switch_goals[self.next_goal], switch, candidate)
        if self.pair.expanded:
            # A tap on a load already in the jaws would fail immediately.
            loaded = self.pair.raised[self.pair.rows, self.objects[candidate]]
            candidate = torch.where(self.touch_goals[candidate] & loaded, drawer, candidate)
        if self.loaded_drop:
            # Only hand off to a loaded drop when an object is already held in the jaws.
            holding = self.pair.raised.any(1)
            candidate = torch.where(self.drop_goals[candidate] & ~holding, drawer, candidate)
        return torch.where(candidate == self.goal,
                           torch.where(self.drawer_goals[self.goal], switch, drawer), candidate)

    def instruct(self, env, goal):
        self.goal = goal
        self.command = self._command(goal)
        if self.is_chain:
            self.chain_stage = torch.zeros_like(goal)
            self.max_stage = torch.zeros_like(goal)
            active = self.chain_atomic[goal, self.chain_stage]
            self._sync_active(env, active, move_fixtures=False)
        else:
            self._sync_active(env, goal, move_fixtures=True)
            is_drop = self.drop_goals[goal]
            self.loaded_place = is_drop
            if is_drop.any():
                # Pre-credit reach through carry so drop tasks only earn set-down and completion.
                self.best = torch.where(is_drop, self.best.new_full((), self._pre_setdown()), self.best)
                self.carried = self.carried | is_drop
                self.carry_side = torch.where(is_drop, self.side, self.carry_side)

    def done_target(self, env):
        """Causal completion supervision target for the currently active task."""
        unit = env.required // env.w.hold_ticks
        at_goal = torch.where(self.hold, env.streak >= unit, self.rest >= 1)
        correct = (env.xyz[:, 1] < 0) == self.side
        at_goal &= (~self.placement | correct) & ~self.done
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
            for pose in self.pair.poses:
                # Parked objects are absent. Canonicalize quaternion sign
                # before RND standardization.
                quat = torch.where(pose[:, 3:4] < 0, -pose[:, 3:], pose[:, 3:])
                state = torch.cat([pose[:, :3]*5, quat], 1)
                parts.append(state.masked_fill(pose[:, :1] > 1., 0.))
            if self.pair.expanded:
                parts.extend([self.centers.flatten(1)*5, self.controls.mount*5])
        if self.controls:
            d = self.controls.drawer
            parts.append(torch.stack([d.position/d.travel, d.velocity,
                                      self.controls.z/TRAVEL, self.controls.speed], 1))
        return torch.cat(parts, 1) if parts else None

    def step(self, env, flags):
        c, r = self.c, self.r
        live = ~self.done
        if self.pair and not self.is_chain:
            # Grandfather only the load already in hand at an interrupt,
            # and only until it comes down. Later wrong pickups still fail.
            self.inherited &= self.pair.raised
            wrong = self.pair.other_raised
            if self.controls:
                wrong = torch.where(self.controls.active[:, None], self.pair.raised, wrong)
            self.wrong_object |= live & (wrong & ~self.inherited).any(1)
            live = live & ~self.wrong_object
        grip = live & env.grasp & env.free
        _, substep_grip, high = env.substeps()
        if self.direct:
            # Require a centered hold at each control tick. Passing through
            # lifting height on the way to a tray should not solve HOLD.
            high = high & (env.xyz[:, 1].abs() <= self.hold_radius)
        env.streak, held = hold_progress(env.streak, high, env.required)
        self.picked |= grip & ~self.switched & (env.xyz[:, 2] >= env.height)
        # Test the nearest physical tray, then check whether it has the requested color.
        x, y, z = env.xyz.unbind(1)
        actual_side = (y < 0).long()
        center = torch.where(actual_side[:, None].bool(), self.centers[:, 1], self.centers[:, 0])
        offset = env.xyz[:, :2]-center
        self.carried &= self.carry_side == actual_side
        self.carry_side = actual_side
        half = footprint(env.sponge[:, 3:], env.half)
        self.carried, over, self.supported, self.released = placement(
            offset, half, -self.bounds, self.bounds, rim=c.rim, carried=self.carried,
            carrying=grip & (z >= c.base_height+c.rim+env.half[:, 2]),
            on_base=(flags[-1] & TRAY_CONTACT) != 0,
            clear=((flags & FOREIGN_CONTACT) == 0).all(0))
        distance = (env.xyz-env.ee).norm(dim=1)
        speed, spin = (self.pair.velocity if self.pair else self.velocity).split(3, 1)
        at_rest = settled(self.released, distance, speed.norm(dim=1), spin.norm(dim=1), c)
        if self.controls:
            fixture_gain, fixture_won = self.controls.step(env, flags, self)
            self.initial_touched |= self.controls.touched & ~self.switched
        self.rest = torch.where(self.placement, (self.rest+1)*at_rest, self.rest)
        if self.pair and self.pair.expanded:
            contact = ((flags & 3) != 0).any(0)
            self.tapped |= live & self.tap & contact
            self.initial_touched |= self.tapped & ~self.switched
            # A tap requires withdrawal without a pinch or push.
            shifted = (env.xyz[:, :2]-self.source).norm(dim=1) > TAP_LIMIT
            self.bad_tap |= live & self.tap & (shifted | substep_grip.any(0) | (z >= self.pair.wrong_height))
            live = live & ~self.bad_tap
            clear = self.tapped & ~contact & ~env.free
            clear_tap = settled(clear, distance, speed.norm(dim=1), spin.norm(dim=1), c)
            self.rest = torch.where(self.tap, (self.rest+1)*clear_tap, self.rest)
        placed = live & self.placement & (self.rest >= c.settle_ticks)
        correct = (y < 0) == self.side
        if not self.is_chain:
            self.wrong |= placed & ~correct
        stage_won = live & ((self.hold & held) | (placed & correct) |
                            (self.tap & (self.rest >= c.settle_ticks)))
        if self.controls:
            stage_won |= live & fixture_won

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
            return r.complete*won

        reach = c.reward.reach*torch.exp(-(distance/c.reward.reach_width).square())
        height = ((z-env.base_z)/(env.height-env.base_z)).clamp(0, 1)
        carry = (1-torch.hypot(x-self.target_x, y-self.target_y)/c.pitch).clamp(0, 1)
        progress = reach + r.touch*env.touch + r.grasp*env.grasp + r.lift*grip*height
        progress += c.reward.carry*grip*self.placement*carry
        landed = self.released & correct & self.placement
        if c.reward.set_down:
            # Preserve earned lift credit while lowering a carried object into
            # the requested tray; running-max prevents farming repeated descent.
            low = self._low_progress(z, env.half[:, 2])
            depositing = over & correct & self.placement & (grip | self.supported)
            lowering = (c.reward.reach + r.touch + r.grasp + r.lift
                        + c.reward.carry*carry + c.reward.set_down*low)
            progress = torch.where(depositing, lowering, progress)
        set_down = (c.reward.reach+r.touch+r.grasp+r.lift+c.reward.carry
                    + c.reward.set_down + r.release
                    + (distance/c.withdraw).clamp_max(1))
        progress = torch.where(landed, set_down, progress)
        progress = torch.where(self.tap, reach+r.touch*self.tapped, progress)
        if self.controls:
            progress = torch.where(self.controls.active, fixture_gain, progress)
        gain = (progress-self.best).clamp_min(0)*live
        self.best += gain

        failed = self.wrong | self.wrong_object
        if self.pair and self.pair.expanded:
            failed |= self.bad_tap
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
        if self.switch_prob and do_switch.any():
            self.goal = torch.where(do_switch, self._handoff(), self.goal)
            self.command = torch.where(do_switch[:, None], self._command(self.goal), self.command)
            if self.pair:
                self.inherited |= do_switch[:, None] & self.pair.raised
                if self.loaded_drop:
                    to_drop = do_switch & self.drop_goals[self.goal]
                    self.drop_object = torch.where(to_drop, self.pair.raised.long().argmax(1), self.drop_object)
            self.tapped &= ~do_switch
            self.switch_pending = self.switch_pending & ~do_switch
            self.switched = self.switched | do_switch
            self.post_switched = self.post_switched | post_switch
            self.best = self.best.masked_fill(do_switch, 0.)
            if self.loaded_drop:
                to_drop = do_switch & self.drop_goals[self.goal]
                self.best = torch.where(to_drop, self.best.new_full((), self._pre_setdown()), self.best)
            self.rest = self.rest.masked_fill(do_switch, 0)
            env.streak = env.streak.masked_fill(do_switch, 0)
            self.carried = self.carried & ~do_switch
            self.released = self.released & ~do_switch
            self._sync_active(env, self.goal, move_fixtures=False, reset_mask=do_switch)
        return reward

    def _goal_metrics(self, success):
        """Attribute each episode to its starting instruction, even after a handoff."""
        metrics = {}
        totals = {}
        rates = []
        for i in self.allowed:
            mask = self.initial_goal == i
            if not mask.any():
                continue
            wins, starts = (success & mask).sum(), mask.sum()
            name, goal = self.names[i], self.goals[i]
            rate = wins / starts
            metrics[name+"_success"] = rate
            rates.append(rate)
            kind = task_type(goal)
            # Adaptive sampling can give the two sides very different denominators.
            won, count = totals.get(kind, (0, 0))
            totals[kind] = won + wins, count + starts
            if self.is_chain:
                continue
            if goal.relation in ("hold", "inside"):
                metrics[name+"_lift"] = (self.picked & mask).sum()/starts
            elif goal.relation != "drop":
                metrics[name+"_touch"] = (self.initial_touched & mask).sum()/starts
        for kind, (wins, starts) in totals.items():
            metrics["task_success_"+kind] = wins / starts
        if self.adaptive_sampling and rates:
            metrics["mean_goal_success"] = torch.stack(rates).mean()
            shares = self.pair_counts.float() / self.pair_counts.sum()
            metrics["adaptive_min_share"] = shares.min()
            metrics["adaptive_max_share"] = shares.max()
        return metrics

    def metrics(self, env):
        metrics = self._goal_metrics(env.success)
        metrics["solver_limit"] = (env.overflow != 0).float().mean()
        layout = self.pair.order if self.pair else self.swap
        if self.pair or not self.direct:
            metrics["swap_fraction"] = layout.float().mean()
        if self.is_chain:
            metrics["chain_stage1"] = (self.max_stage >= 1).float().mean()
            if (self.chain_lengths >= 3).any():
                three = self.chain_lengths[self.goal] >= 3
                metrics["chain_stage2"] = ((self.max_stage >= 2) & three).sum()/three.sum().clamp_min(1)
            return metrics
        if self.pair:
            metrics["wrong_object"] = self.wrong_object.float().mean()
            if self.hold.any():
                metrics["hold_success"] = (env.success & self.hold).sum()/self.hold.sum()
        floor_place = self.placement & ~self.drop_goals[self.active_atomic]
        for i, name in enumerate(SIDES[:len(self.trays)]):
            if name in self.names:  # Direction already reports the requested side.
                continue
            placement = (self.side == i) & floor_place
            if placement.any():
                metrics[name+"_success"] = (env.success & placement).sum()/placement.sum()
        if self.pair or not self.direct:
            original = (layout == 0) & floor_place
            if original.any():
                metrics["original_success"] = (env.success & original).sum()/original.sum()
            if self.flips:
                swapped = (layout == 1) & floor_place
                if swapped.any():
                    metrics["swapped_success"] = (env.success & swapped).sum()/swapped.sum()
        if self.switch_prob > 0:
            metrics["switch_rate"] = self.switched.float().mean()
            if self.switched.any():
                metrics["switch_success"] = (env.success & self.switched).sum()/self.switched.sum()
            if self.post_switched.any():
                metrics["post_switch_success"] = (env.success & self.post_switched).sum()/self.post_switched.sum()
        if self.placement.any():
            metrics["wrong_tray"] = self.wrong.sum()/self.placement.sum()
        return metrics
