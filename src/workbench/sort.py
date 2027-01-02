"""Warp tasks with a shared instruction vocabulary and physical placement rules.

The color study supplies a color goal and hides the layout. Direct instructions
supply a side, with identical tray appearance. A partial desk must contain
the requested item. Its slot and the camera test are independent of the
destination. Only the value function and reward see target coordinates.
"""
import math
from pathlib import Path

from omegaconf import OmegaConf

import torch
import warp as wp

from src.policy.instruction import SIDES, instruction_bank
from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.lift import hold_progress
from src.tasks.placement import settled
from src.workbench.chains import CHAINS, atomic_vocabulary
from src.workbench.interactions import TRAVEL, Controls
from src.workbench.layouts import TAP_LIMIT
from src.workbench.masks import Masks
from src.workbench.objects import Objects
from src.policy.workbench_spec import resolve_workbench
from src.workbench.vocabulary import GOALS, direct_goals, goal_name, goal_vectors, vocabulary
from src.workbench.world import TRAYS, TRAY_COLORS, add_fixture


def _rotate_inv(quat, vec):
    """Rotate world-frame vectors into a body's local frame given wxyz quaternions."""
    w, x, y, z = quat.unbind(-1)
    xyz = torch.stack((x, y, z), -1)
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec - w.unsqueeze(-1) * t + torch.cross(xyz, t, dim=-1)


def goal_history(w):
    """Reject contaminated transfers, including indirect exposure in earlier stages."""
    spec = resolve_workbench(w.sort)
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
        current.update(goal_name(g) for g in CHAINS[key])
    if spec.holdout is not None and spec.holdout in current:
        raise ValueError(f"Parent already trained on {spec.holdout}")
    return sorted(current)


def fixtures(c):
    return TRAYS[:resolve_workbench(c).trays]


def task_type(goal):
    """Pool object and destination variants, keeping loaded drops separate."""
    if isinstance(goal, tuple):
        return "chain"
    if goal.subject in ("drawer", "switch"):
        return goal.subject
    if goal.relation == "on":
        return "stack"
    return "place" if goal.relation == "inside" else goal.relation


def add_trays(spec, w):
    c = w.machine
    wb = resolve_workbench(w.sort)
    for i, name in enumerate(fixtures(w.sort)):
        add_fixture(spec, name, [c.center_x, (1-2*i)*c.pitch], c)
        if wb.uses_bank:
            spec.body(name).mocap = True


class Sort:
    def __init__(self, env, jaw, base_tag, wall_tag):
        w = env.w
        self.c = c = w.machine
        self.spec = spec = resolve_workbench(w.sort)
        self.direct = spec.direct
        if self.direct and not spec.multi_object and w.curriculum.enabled:
            raise ValueError("Identical trays have no layout curriculum")
        self.goals, self.names, self.allowed = vocabulary(w.sort)
        self.training_ids = torch.tensor(self.allowed, device=env.q.device)
        self.has_stack = spec.has_stack
        self.gate_keys = [self.names[i]+"_success" for i in self.allowed
                          if (self.direct or self.goals[i].destination)
                          and (spec.is_chain or self.goals[i].relation not in ("on", "stack_drop"))]
        self.hold_radius = w.sort.hold_radius if self.direct else None
        bad_worlds = (env.n % 2 != 0) if self.has_stack else (env.n % (2*len(self.allowed)) != 0)
        if (bad_worlds or w.drawer.enabled or c.enabled
                or w.latency.enabled or w.dr.scale or w.dynamics.scale or w.hiwonder.enabled
                or w.workspace.size_jitter or not w.mount.enabled or not w.episode_ticks):
            raise ValueError("Use balanced pairs for every training goal and fixed sensors and dynamics")
        # Evaluation always tests both layouts, including early checkpoints.
        self.layout_level = 0. if w.curriculum.enabled and not env.audit else 1.
        self.goal_mix_levels = None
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
        self.is_chain = spec.is_chain
        self.has_touch = spec.touch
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
        self.loaded_drop = spec.loaded_drop
        self.loaded_stack = spec.loaded_stack
        self.stack_hover_m = float(w.sort.get("stack_hover_m", 0.018))
        self.stack_share = float(w.sort.get("stack_share", 0.25)) if spec.stack else 0.0
        self.loaded_stack_share = float(w.sort.get("loaded_stack_share", 0.15)) if spec.loaded_stack else 0.0
        if self.stack_hover_m < 0:
            raise ValueError("stack_hover_m must be nonnegative")
        if self.has_stack:
            if not 0.0 <= self.stack_share < 1.0 or not 0.0 <= self.loaded_stack_share < 1.0:
                raise ValueError("Stack shares must lie in [0, 1)")
            if self.stack_share + self.loaded_stack_share >= 1.0:
                raise ValueError("Combined stack shares must leave room for non-stack tasks")
        self.stack_pos = [pos for pos, i in enumerate(self.allowed)
                          if not self.is_chain and self.goals[i].relation == "on"]
        self.loaded_stack_pos = [pos for pos, i in enumerate(self.allowed)
                                 if not self.is_chain and self.goals[i].relation == "stack_drop"]
        self.base_pos = [pos for pos, i in enumerate(self.allowed)
                         if self.is_chain or self.goals[i].relation not in ("on", "stack_drop")]
        if self.has_stack and env.n // 2 < (bool(self.base_pos) + bool(self.stack_pos) + bool(self.loaded_stack_pos)):
            raise ValueError("Need enough worlds for at least one pair per active task group")
        self.loaded_bank = None
        if self.adaptive_sampling:
            self.adaptive_history = torch.zeros(
                (len(self.allowed), self.adaptive_window), device=env.q.device)
            self.adaptive_counts = torch.zeros(
                len(self.allowed), dtype=torch.long, device=env.q.device)
            self.pair_counts = torch.full(
                (len(self.allowed),), env.n // (2*len(self.allowed)),
                dtype=torch.long, device=env.q.device)
        if spec.fixtures:
            if not self.is_chain and not 0 <= w.sort.mix_start < w.sort.mix_end <= 1:
                raise ValueError("Expected 0 <= mix_start < mix_end <= 1")
            self.controls = Controls(env, jaw)
        self.mix_gate_keys = [] if self.is_chain else [
            (self.names[i], self.names[i] + ("_lift" if self.goals[i].relation in ("hold", "inside", "on") else "_success"))
            for i in self.allowed
        ]
        self.atomic_goals = (
            atomic_vocabulary(direct_goals, spec.objects, SIDES) if self.is_chain else self.goals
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
        tray_names = SIDES if self.direct else TRAYS
        self.destinations = torch.tensor([
            tray_names.index(g.destination) if g.relation in ("inside", "drop") else -1
            for g in self.atomic_goals], device=env.q.device)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]
        self.pair = Objects(env, jaw, self.velocity) if spec.multi_object else None
        if self.pair:
            ids = {name: i for i, name in enumerate(self.pair.names)}
            self.objects = self.training_ids.new_tensor([
                0 if g.subject in ("drawer", "switch", "drop") else ids[g.subject] for g in self.atomic_goals])
            self.stack_bases = self.training_ids.new_tensor([
                ids[g.destination] if g.relation in ("on", "stack_drop") else 0 for g in self.atomic_goals])
        self.touch_goals = torch.tensor([g.relation == "touch" for g in self.atomic_goals], device=env.q.device)
        self.stack_goals = torch.tensor([g.relation == "on" for g in self.atomic_goals], device=env.q.device)
        self.stack_drop_goals = torch.tensor([g.relation == "stack_drop" for g in self.atomic_goals], device=env.q.device)
        self.drop_goals = torch.tensor([g.relation in ("drop", "stack_drop") for g in self.atomic_goals], device=env.q.device)
        self.atomic_names = [goal_name(g, multi_object=spec.multi_object) for g in self.atomic_goals]
        self.atomic_index = {name: i for i, name in enumerate(self.atomic_names)}
        # Pool random stack pairs into one advantage/RND group (and loaded_stack
        # into one) so normalization and curiosity gates never see sparse 0-1 tick groups.
        if self.has_stack:
            group_map = []
            next_id = 0
            stack_gid = sd_gid = None
            for g in self.goals:
                if not self.is_chain and g.relation == "on":
                    if stack_gid is None:
                        stack_gid = next_id
                        next_id += 1
                    group_map.append(stack_gid)
                elif not self.is_chain and g.relation == "stack_drop":
                    if sd_gid is None:
                        sd_gid = next_id
                        next_id += 1
                    group_map.append(sd_gid)
                else:
                    group_map.append(next_id)
                    next_id += 1
            self.goal_group = torch.tensor(group_map, dtype=torch.long, device=env.q.device)
            self.num_groups = next_id
        else:
            self.goal_group = torch.arange(len(self.goals), dtype=torch.long, device=env.q.device)
            self.num_groups = len(self.goals)
        if self.loaded_drop or self.loaded_stack:
            import numpy as np
            from src.workbench.loaded import LoadedBank
            seed = (w.eval_seed if env.audit else w.seed) + 70_000
            self.loaded_bank = LoadedBank(env, self, np.random.default_rng(seed))

    @property
    def group(self):
        return self.goal_group[self.goal]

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
        if self.has_stack:
            dev = env.q.device
            total_pairs = env.n // 2
            stack_pairs = max(1, round(total_pairs * self.stack_share)) if self.stack_pos else 0
            sd_pairs = max(1, round(total_pairs * self.loaded_stack_share)) if self.loaded_stack_pos else 0
            base_pairs = total_pairs - stack_pairs - sd_pairs
            chunks = []
            if base_pairs > 0:
                base_t = torch.tensor(self.base_pos, dtype=torch.long, device=dev)
                reps = base_pairs // len(self.base_pos)
                rem = base_pairs % len(self.base_pos)
                if reps:
                    chunks.append(base_t.repeat(reps))
                if rem:
                    chunks.append(base_t[torch.randperm(len(self.base_pos), device=dev)[:rem]])
            if stack_pairs > 0:
                stack_t = torch.tensor(self.stack_pos, dtype=torch.long, device=dev)
                chunks.append(stack_t[torch.randint(len(self.stack_pos), (stack_pairs,), device=dev)])
            if sd_pairs > 0:
                sd_t = torch.tensor(self.loaded_stack_pos, dtype=torch.long, device=dev)
                chunks.append(sd_t[torch.randint(len(self.loaded_stack_pos), (sd_pairs,), device=dev)])
            pair_goal_pos = torch.cat(chunks)
            pair_id = case // 2
            goal_pos = pair_goal_pos[pair_id]
            self.flips = total_pairs if self.controls else round(self.layout_level * total_pairs)
            layout = (case % 2) * (pair_id < self.flips).long()
            if self.goal_mix_levels is not None:
                mixed_base = (torch.rand(total_pairs, device=dev) < self.goal_mix_levels[pair_goal_pos])[pair_id]
            else:
                mixed_base = pair_id < round(self.layout_level * total_pairs)
        elif self.adaptive_sampling and not env.audit:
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
        goal = self.training_ids[goal_pos]
        if self.pair:
            self.pair.place(self, layout, goal)
        else:
            self.place_object(env.sponge, env.half)
        if self.pair:
            eligible_drop = self.pair.active.clone()
            is_sd = self.stack_drop_goals[goal]
            if is_sd.any():
                eligible_drop[self.pair.rows[is_sd], self.stack_bases[goal][is_sd]] = False
            if self.pair.expanded or is_sd.any():
                scores = torch.rand(eligible_drop.shape, device=layout.device)
                sampled = scores.masked_fill(~eligible_drop, -1).argmax(1)
                self.drop_object = sampled if self.pair.expanded else torch.where(is_sd, sampled, layout)
            else:
                self.drop_object = layout.clone()
        else:
            self.drop_object = layout.clone()
        self.initial_goal = goal.clone()
        self.switch_pending = torch.zeros_like(goal, dtype=torch.bool)
        self.switched = torch.zeros_like(goal, dtype=torch.bool)
        self.post_switched = torch.zeros_like(goal, dtype=torch.bool)
        self.switch_at = torch.zeros_like(goal)
        self.next_goal = goal.clone()
        if self.switch_prob > 0 and not env.audit:
            self.switch_pending = (torch.rand(env.n, device=env.q.device) < self.switch_prob) & ~self.drop_goals[goal]
            # Uniformly sample a distinct second goal from allowed atomic goals.
            if self.pair and self.pair.expanded:
                eligible = self.pair.active[:, self.objects[self.training_ids]]
                if self.has_stack:
                    needs_base = self.stack_goals[self.training_ids] | self.stack_drop_goals[self.training_ids]
                    base_ok = self.pair.active[:, self.stack_bases[self.training_ids]]
                    eligible = eligible & (~needs_base[None, :] | base_ok)
                eligible[self.pair.rows, goal_pos] = False
                scores = torch.rand(eligible.shape, device=goal.device)
                self.next_goal = self.training_ids[scores.masked_fill(~eligible, -1).argmax(1)]
            else:
                offset = torch.randint(1, len(self.allowed), goal.shape, device=goal.device)
                self.next_goal = self.training_ids[(goal_pos + offset) % len(self.allowed)]
            pre = torch.rand(env.n, device=env.q.device) < self.switch_pre_prob
            ticks = torch.randint(
                self.switch_min_ticks, self.switch_max_ticks + 1, (env.n,), device=env.q.device)
            self.switch_at = torch.where(self.switch_pending & pre, ticks, torch.zeros_like(ticks))
        if self.controls:
            self.controls.reset(zero=self.is_chain)
            if not self.is_chain:
                mixed = mixed_base | self.switch_pending
                active_obj = torch.where(self.drop_goals[goal], self.drop_object, self.objects[goal])
                fixture = self.drawer_goals[goal] | self.switch_goals[goal]
                obj_ids = torch.arange(len(self.pair.names), device=goal.device)[None, :]
                keep = (active_obj[:, None] == obj_ids) & ~fixture[:, None]
                if self.has_stack:
                    keep = keep | ((self.stack_goals[goal] | self.stack_drop_goals[goal])[:, None]
                                   & (self.stack_bases[goal][:, None] == obj_ids))
                self.pair.active = self.pair.active & (mixed[:, None] | keep)
                # Preserve the original camera proposal center. Park unused bodies
                # separately on the floor, outside the reachable workspace.
                for i, body in enumerate(self.pair.poses):
                    parked = ~self.pair.active[:, i]
                    if parked.any():
                        body[:, 0].masked_fill_(parked, 2. + i)
        if self.pair:
            self.inherited = torch.zeros(
                (env.n, len(self.pair.names)), dtype=torch.bool, device=env.q.device)
        self.best = torch.zeros(env.n, device=env.q.device, dtype=env.q.dtype)
        self.supported = torch.zeros_like(self.swap, dtype=torch.bool)
        self.released = torch.zeros_like(self.supported)
        self.picked = torch.zeros_like(self.supported)
        self.wrong = torch.zeros_like(self.supported)
        self.wrong_object = torch.zeros_like(self.supported)
        self.done = torch.zeros_like(self.supported)
        self.rest = torch.zeros_like(self.swap)
        self.tapped = torch.zeros_like(self.supported)
        self.initial_touched = torch.zeros_like(self.supported)
        self.loaded_place = torch.zeros_like(self.supported)
        self.instruct(env, goal)

    def _stack_base(self):
        rows = self.pair.rows
        pose = self.pair.all_poses[rows, self.base_idx]
        vel = self.pair.all_velocities[rows, self.base_idx]
        half = self.pair.sizes[rows, self.base_idx]
        return pose[:, :3], pose[:, 3:], vel, half

    def _target_dist(self, env):
        tray_z = self.c.base_height + env.half[:, 2]
        target = torch.stack((self.target_x, self.target_y, tray_z), 1)
        if self.has_stack and self.stack.any():
            base_xyz, _, _, base_half = self._stack_base()
            hover_z = base_xyz[:, 2] + base_half[:, 2] + env.half[:, 2] + self.stack_hover_m
            stack_target = torch.stack((base_xyz[:, 0], base_xyz[:, 1], hover_z), 1)
            target = torch.where(self.stack[:, None], stack_target, target)
        return (env.xyz - target).norm(dim=1)

    def _pre_setdown(self):
        return self.c.reward.reach + self.r.touch + self.r.grasp + self.r.lift

    def apply_loaded(self, env, q, raw, *, force=False):
        if self.loaded_bank is None or (env.audit and not force):
            return q, raw
        q, raw = self.loaded_bank.apply(env, self, q, raw)
        if self.loaded_place.any():
            self.start_dist = torch.where(self.loaded_place, self._target_dist(env), self.start_dist)
            self.best = torch.where(self.loaded_place, self.best.new_full((), self._pre_setdown()), self.best)
        return q, raw

    def _sync_active(self, env, active, *, move_fixtures, reset_mask=None):
        self.stack = self.stack_goals[active] | self.stack_drop_goals[active]
        if self.pair:
            obj = torch.where(self.drop_goals[active], self.drop_object, self.objects[active])
            self.pair.select(env, obj)
            self.base_idx = self.stack_bases[active]
            self.subject_half_z = env.half[:, 2]
            if hasattr(env, "support_targets") and env.support_targets is not None:
                support_ids = torch.where(self.stack, self.pair.geom_ids[self.base_idx], -1)
                wp.to_torch(env.support_targets).copy_(support_ids)
        if self.has_touch:
            if reset_mask is None:
                self.source = env.xyz[:, :2].clone()
                self.bad_tap = torch.zeros_like(self.swap, dtype=torch.bool)
            else:
                self.source = torch.where(reset_mask[:, None], env.xyz[:, :2], self.source)
        self.active_atomic = active
        destination = self.destinations[active]
        self.placement = destination >= 0
        self.tap = self.touch_goals[active]
        self.hold = ~self.placement & ~self.stack & ~self.tap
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
        dist = self._target_dist(env)
        if reset_mask is None:
            self.start_dist = dist
        else:
            self.start_dist = torch.where(reset_mask, dist, self.start_dist)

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
        if self.has_touch:
            # A tap on a load already in the jaws would fail immediately.
            loaded = self.pair.raised[self.pair.rows, self.objects[candidate]]
            candidate = torch.where(self.touch_goals[candidate] & loaded, drawer, candidate)
        if self.loaded_drop or self.loaded_stack:
            # Only hand off to a loaded drop when an eligible object is already held in the jaws.
            holding = self.pair.raised.any(1)
            is_tray_drop = self.drop_goals[candidate] & ~self.stack_drop_goals[candidate]
            candidate = torch.where(is_tray_drop & ~holding, drawer, candidate)
            if self.loaded_stack:
                base = self.stack_bases[candidate]
                other_held = self.pair.raised.scatter(1, base[:, None], False).any(1)
                candidate = torch.where(self.stack_drop_goals[candidate] & ~other_held, drawer, candidate)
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
            if self.pair and self.stack_drop_goals[goal].any():
                is_sd = self.stack_drop_goals[goal]
                base = self.stack_bases[goal]
                bad = is_sd & ((self.drop_object == base) | ~self.pair.active[self.pair.rows, self.drop_object])
                if bad.any():
                    eligible = self.pair.active.clone()
                    eligible[self.pair.rows[bad], base[bad]] = False
                    scores = torch.rand(eligible.shape, device=goal.device)
                    picked = scores.masked_fill(~eligible, -1).argmax(1)
                    self.drop_object = torch.where(bad, picked, self.drop_object)
            self._sync_active(env, goal, move_fixtures=True)
            is_drop = self.drop_goals[goal]
            self.loaded_place = is_drop
            if is_drop.any():
                # Pre-credit progress at the initial pose so drop tasks only earn
                # moving closer to the tray floor, release and settle.
                self.best = torch.where(is_drop, self.best.new_full((), self._pre_setdown()), self.best)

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
        state = torch.stack([self.target_y/self.c.pitch, self.supported, self.best,
                            self.rest/self.c.settle_ticks], 1)
        if self.controls:
            state = torch.cat((state, self.controls.privileged()), 1)
        if self.has_stack:
            base_xyz, _, _, base_half = self._stack_base()
            place_z = base_xyz[:, 2] + base_half[:, 2] + self.subject_half_z
            goal_xyz = torch.where(
                self.stack[:, None],
                torch.stack((base_xyz[:, 0], base_xyz[:, 1], place_z), 1),
                torch.stack((self.target_x, self.target_y, self.c.base_height + self.subject_half_z), 1),
            )
            subject_xyz = self.pair.all_poses[self.pair.rows, self.pair.index, :3]
            rel = torch.where((self.placement | self.stack)[:, None], (goal_xyz - subject_xyz) * 10., 0.)
            state = torch.cat((state, goal_xyz * 5., rel, self.stack.float()[:, None]), 1)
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
                parts.append(self.centers.flatten(1)*5)
                if self.controls and self.controls.mount is not None:
                    parts.append(self.controls.mount*5)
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
        # Test the nearest physical tray, then check whether it has the requested color.
        x, y, z = env.xyz.unbind(1)
        actual_side = (y < 0).long()
        center = torch.where(actual_side[:, None].bool(), self.centers[:, 1], self.centers[:, 0])
        offset = env.xyz[:, :2]-center
        centered = ((offset >= -self.bounds) & (offset <= self.bounds)).all(-1)
        on_base = (flags[-1] & TRAY_CONTACT) != 0
        clear = ((flags & FOREIGN_CONTACT) == 0).all(0)
        tray_supported = centered & on_base
        tray_released = tray_supported & clear
        distance = (env.xyz-env.ee).norm(dim=1)
        speed, spin = (self.pair.velocity if self.pair else self.velocity).split(3, 1)
        still = (speed.norm(dim=1) < c.speed) & (spin.norm(dim=1) < c.spin)
        at_rest = tray_released & still
        lift_z = torch.full_like(z, env.height)
        if self.has_stack:
            base_xyz, base_quat, base_vel, base_half = self._stack_base()
            hover_z = base_xyz[:, 2] + base_half[:, 2] + env.half[:, 2] + self.stack_hover_m
            lift_z = torch.where(self.stack, torch.minimum(lift_z, hover_z), lift_z)
            local = _rotate_inv(base_quat, env.xyz - base_xyz)
            stack_centered = (local[:, 0].abs() <= base_half[:, 0]) & (local[:, 1].abs() <= base_half[:, 1])
            above_base = env.xyz[:, 2] >= base_xyz[:, 2] + base_half[:, 2]
            base_grounded = ~self.pair.raised[self.pair.rows, self.base_idx]
            stack_supported = stack_centered & above_base & on_base & base_grounded
            stack_released = stack_supported & clear
            base_speed, base_spin = base_vel.split(3, 1)
            base_still = (base_speed.norm(dim=1) < c.speed) & (base_spin.norm(dim=1) < c.spin)
            stack_at_rest = stack_released & still & base_still
            self.supported = torch.where(self.stack, stack_supported, tray_supported)
            self.released = torch.where(self.stack, stack_released, tray_released)
        else:
            stack_centered = above_base = torch.zeros_like(tray_supported)
            self.supported = tray_supported
            self.released = tray_released
        self.picked |= grip & ~self.switched & (z >= lift_z)
        if self.controls:
            fixture_gain, fixture_won = self.controls.step(env, flags, self)
            self.initial_touched |= self.controls.touched & ~self.switched
        self.rest = torch.where(self.placement, (self.rest+1)*at_rest, self.rest)
        if self.has_stack:
            self.rest = torch.where(self.stack, (self.rest+1)*stack_at_rest, self.rest)
        if self.has_touch:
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
        stacked = live & self.stack & (self.rest >= c.settle_ticks)
        correct = (y < 0) == self.side
        if not self.is_chain:
            self.wrong |= placed & ~correct
        stage_won = live & ((self.hold & held) | (placed & correct) | stacked |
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
                self.supported = self.supported & ~advance
                self.released = self.released & ~advance
                active = self.chain_atomic[self.goal, self.chain_stage]
                self._sync_active(env, active, move_fixtures=False, reset_mask=advance)
            return r.complete*won

        reach = c.reward.reach*torch.exp(-(distance/c.reward.reach_width).square())
        height = ((z-env.base_z)/(lift_z-env.base_z).clamp_min(1e-3)).clamp(0, 1)
        carry_rate = c.reward.carry / c.pitch
        closer = (self.start_dist - self._target_dist(env)).clamp_min(0)
        carrying = self.placement | self.stack
        progress = reach + r.touch*env.touch + r.grasp*env.grasp + r.lift*grip*height
        progress += carry_rate*grip*carrying*closer
        # Loaded drops and loaded stacks start pre-credited at _pre_setdown(),
        # so carrying while gripped must pay immediately even below env.height.
        loaded_carry = self.loaded_place & grip
        progress = torch.where(loaded_carry, self._pre_setdown() + carry_rate*closer, progress)
        depositing = ((self.placement & centered & correct)
                      | (self.stack & stack_centered & above_base)) & (grip | self.supported)
        lowering = self._pre_setdown() + carry_rate*closer
        progress = torch.where(depositing, lowering, progress)
        landed = (self.released & correct & self.placement) | (self.released & self.stack)
        set_down = self._pre_setdown()+carry_rate*self.start_dist+r.release
        progress = torch.where(landed, set_down, progress)
        progress = torch.where(self.tap, reach+r.touch*self.tapped, progress)
        if self.controls:
            progress = torch.where(self.controls.active, fixture_gain, progress)
        gain = (progress-self.best).clamp_min(0)*live
        self.best += gain

        failed = self.wrong | self.wrong_object
        if self.has_touch:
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
                if self.loaded_drop or self.loaded_stack:
                    to_drop = do_switch & self.drop_goals[self.goal]
                    held_mask = self.pair.raised
                    if self.loaded_stack:
                        to_sd = to_drop & self.stack_drop_goals[self.goal]
                        if to_sd.any():
                            held_mask = held_mask.clone()
                            held_mask[self.pair.rows[to_sd], self.stack_bases[self.goal][to_sd]] = False
                    self.drop_object = torch.where(to_drop, held_mask.long().argmax(1), self.drop_object)
            self.tapped &= ~do_switch
            self.switch_pending = self.switch_pending & ~do_switch
            self.switched = self.switched | do_switch
            self.post_switched = self.post_switched | post_switch
            self.best = self.best.masked_fill(do_switch, 0.)
            if self.loaded_drop or self.loaded_stack:
                to_drop = do_switch & self.drop_goals[self.goal]
                self.loaded_place = torch.where(do_switch, self.drop_goals[self.goal], self.loaded_place)
                self.best = torch.where(to_drop, self.best.new_full((), self._pre_setdown()), self.best)
            self.rest = self.rest.masked_fill(do_switch, 0)
            env.streak = env.streak.masked_fill(do_switch, 0)
            self.supported = self.supported & ~do_switch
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
            if goal.relation in ("hold", "inside", "on"):
                metrics[name+"_lift"] = (self.picked & mask).sum()/starts
            elif goal.relation not in ("drop", "stack_drop"):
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
