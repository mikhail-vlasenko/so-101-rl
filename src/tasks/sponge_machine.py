"""Two open trays and a central sponge exchange for the wrist memory task.

The source and both color bits are balanced across worlds, shuffled each
reset. Output color is reserved in advance for paired tests but inaccessible
to the policy and value function before emission. A wrong placement ends the
episode too. Report destination accuracy separately from physical completion.
"""
from collections import deque
import math

import torch

from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.placement import footprint, placement, settled

STAGES = ("deposit", "deliver", "transfer", "rule", "delay")
# Source side, visible color, output phase, processing, timer, progress,
# destination (after emission), deposit-only flag and current rule strength.
EXTRA = 9
TRAY_WALLS = ("partition_3", "rim_-1_1", "rim_1_1")
MEMORY_BITS = ("source", "input_color", "red_destination", "visible_color", "destination")


def enabled(w):
    return "machine" in w and w.machine.enabled


def destination(source, incoming, outgoing):
    """Zero means left (+Y) or red. One means right (-Y) or green."""
    return source ^ incoming ^ outgoing


def half_width(c):
    return (c.pitch-c.wall)/2


def add_machine(spec, c):
    """One support slab ensures a common, continuous floor across all trays."""
    import mujoco

    box = mujoco.mjtGeom.mjGEOM_BOX
    base = spec.worldbody.add_body(name="sponge_machine", pos=[c.center_x, 0, 0])
    x, y, t = c.half_depth, half_width(c), c.wall/2
    z = c.base_height+c.rim/2
    half = spec.geom("cube_geom").size
    if (min(x, y, t, c.base_height, c.rim) <= 0 or c.jitter_xy < 0
            or min(x, y) <= max(half)+c.jitter_xy):
        raise ValueError("Sponge and spawn jitter must fit inside the machine trays")

    def part(name, pos, size, color):
        base.add_geom(name=name, type=box, pos=pos, size=size, rgba=[*color, 1])

    dark, blue, wood = [.17, .24, .32], [.10, .48, .77], [.68, .47, .28]
    shift = c.pitch/2 if c.single_tray else 0.
    part("machine_base", [0, shift, c.base_height/2], [x+2*t, c.pitch+y+2*t-shift, c.base_height/2], dark)
    for i, offset in enumerate((-1.5, -.5, .5, 1.5)):
        if c.single_tray and i == 0:
            continue
        part(f"partition_{i}", [0, offset*c.pitch, z], [x, t, c.rim/2], blue if i in (1, 2) else wood)
    for side in (-1, 1):
        for lane in ((0, 1) if c.single_tray else (-1, 0, 1)):
            part(f"rim_{side}_{lane}", [side*(x+t), lane*c.pitch, z],
                 [t, c.pitch/2, c.rim/2], wood if lane else blue)
    spec.body("cube").pos = [c.center_x, 0, c.base_height+half[2]]


def tray_geoms(model):
    """The center walls remain fixed. Reflect only the support and outer walls."""
    return [model.geom(name).id for name in ("machine_base", *TRAY_WALLS)]


class Schedule:
    """Advance only on complete windows of the current task. Rehearsals don't vote."""
    def __init__(self, c):
        self.c = c
        self.stage = c.stage
        if c.single_tray and self.stage in ("rule", "delay"):
            raise ValueError("Color-rule trials need both return trays")
        self.delay = 1 if self.stage == "delay" else 0
        self.ramp = c.rule_updates
        self.window = deque(maxlen=c.window_updates)
        if (self.stage not in STAGES or len(c.delay_ticks) < 2 or
                any(type(t) is not int or t < 1 for t in c.delay_ticks) or
                sorted(set(c.delay_ticks)) != list(c.delay_ticks) or
                len(c.thresholds) != len(STAGES) or not all(0 < p <= 1 for p in c.thresholds)
                or c.window_updates < 1 or c.rule_updates < 1 or not 0 <= c.rehearsal < 1):
            raise ValueError("Invalid machine stages, delays, thresholds or promotion window")

    @property
    def strength(self):
        if self.stage in ("deposit", "deliver", "transfer"):
            return 0.
        return min(1., self.ramp/self.c.rule_updates)

    @property
    def ticks(self):
        return self.c.delay_ticks[self.delay]

    @property
    def progress(self):
        if not self.c.advance:
            return None
        start = STAGES.index(self.c.stage)
        stop = STAGES.index("transfer") if self.c.single_tray else STAGES.index("rule")+len(self.c.delay_ticks)-1
        if start == stop:
            return None
        position = STAGES.index(self.stage)
        if self.stage == "rule":
            position -= 1-self.strength
        elif self.stage == "delay":
            position += self.delay-1
        return (position-start)/(stop-start)

    def observe(self, rate):
        if not self.c.advance or (self.c.single_tray and self.stage == "transfer"):
            return False
        if self.stage == "rule" and self.strength < 1:
            self.ramp += 1
            return False
        self.window.append(rate)
        i = STAGES.index(self.stage)
        if len(self.window) < self.window.maxlen or sum(self.window)/len(self.window) < self.c.thresholds[i]:
            return False
        if self.stage in ("rule", "delay"):
            if self.delay+1 == len(self.c.delay_ticks):
                return False
            self.delay += 1
        self.stage = STAGES[min(i+1, len(STAGES)-1)]
        if self.stage == "rule":
            self.ramp = 1
        self.window.clear()
        return True


class Machine:
    def __init__(self, env):
        w = env.w
        c = self.c = w.machine
        self.schedule = Schedule(c)
        if c.memory_weight < 0 or (c.memory_weight and w.network.hidden < len(MEMORY_BITS)):
            raise ValueError("Check memory supervision weight and GRU width")
        if (w.memory != "gru" or w.worlds % 8 or w.episode_ticks is None or w.episode_ticks <= self.schedule.ticks
                or w.curriculum.enabled or w.drawer.enabled or w.latency.enabled or w.dr.scale
                or w.dynamics.scale or not w.hiwonder.enabled or w.hiwonder.raised_probability
                or not w.alignment):
            raise ValueError("Use recipe=sponge_machine with fixed sensors and a multiple of eight worlds")
        if (c.reward.set_down < 0 or type(c.settle_ticks) is not int or min(c.settle_ticks, c.speed, c.spin,
                c.withdraw, c.reward.reach_width) <= 0 or c.lift_height <= c.rim+env.half[0, 2]):
            raise ValueError("Check machine lift, clearance, set-down credit and settling parameters")
        self.support = env.model.geom("machine_base").id
        if c.single_tray:
            import warp as wp

            self.tray_ids = tray_geoms(env.model)
            self.tray_y = env.q.new_tensor(env.model.geom_pos[self.tray_ids, 1])
            # Warp caches static world geometry once at make_data.
            self.geom_xpos = wp.to_torch(env.d.geom_xpos)
        dof = int(env.model.joint("cube_joint").dofadr[0])
        self.velocity = env.v[:, dof:dof+6]
        self.colors = env.q.new_tensor(list(map(list, c.colors)))
        if self.colors.shape != (2, 3) or torch.equal(*self.colors) or not ((self.colors >= 0) & (self.colors <= 1)).all():
            raise ValueError("Expected two distinct RGB triples in [0, 1]")
        self.center = env.q.new_tensor([c.center_x, 0., c.base_height+float(env.half[0, 2])])
        self.bounds = env.q.new_tensor([c.half_depth, half_width(c)])
        self.park = env.q.new_tensor([-10., 0., float(env.half[0, 2])])
        self.orientation = env.q.new_tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        self.tick_seconds = env.steps*env.model.opt.timestep

    def reset(self, env):
        n = env.n
        c = self.c
        order = torch.randperm(n, device=env.q.device)
        self.case = order % 8
        self.source = self.case // 4
        self.incoming = self.case // 2 % 2
        self.outgoing = self.case % 2
        self.target = self.source if c.single_tray else destination(self.source, self.incoming, self.outgoing)
        stage = self.schedule.stage
        if c.single_tray:
            if stage in ("rule", "delay"):
                raise ValueError("Color-rule trials need both return trays")
            self.geom_xpos[:, self.tray_ids, 1] = (1-2*self.source[:, None])*self.tray_y
        count = int(n*c.rehearsal) if stage == "deliver" and not env.audit else 0
        if c.single_tray:
            if count % 8:
                raise ValueError("Single-tray rehearsal needs a multiple of eight worlds")
            self.rehearsal = order < count
        else:
            self.rehearsal = torch.randperm(n, device=env.q.device) < count
        self.deposit_only = self.rehearsal | (stage == "deposit")
        self.output = ~self.rehearsal & (stage == "deliver")
        self.wait = torch.zeros_like(order)
        self.done = self.wait.bool()
        self.pickup = self.wait.bool()
        self.over_machine = self.wait.bool()
        self.on_machine = self.wait.bool()
        self.released = self.wait.bool()
        self.accepted = self.wait.bool()
        self.second = self.wait.bool()
        self.placed = self.wait.bool()
        self.correct = self.wait.bool()
        self.carried = self.wait.bool()
        self.finish_tick = self.wait.clone()
        self.best = env.q.new_zeros(n)
        self.just_accepted = self.wait.bool()
        env.xyz[:] = self.center
        self.source_y = (1-2*self.source.float())*c.pitch
        env.xyz[:, 1] = torch.where(self.output, 0., self.source_y)
        jitter = torch.empty_like(env.xyz[:, :2]).uniform_(-c.jitter_xy, c.jitter_xy)
        env.xyz[:, :2] += jitter*(~self.output[:, None])
        env.sponge[:, 3:] = self.orientation
        env.base_z = env.xyz[:, 2].clone()
        self.paint(env)

    def paint(self, env):
        self.color = torch.where(self.output, self.outgoing, self.incoming)
        # A gray scrub layer hides the color on overhead approaches.
        for geom in env.workspace.layers:
            env.desk.rgba[:, geom, :3] = self.colors[self.color]

    def privileged(self):
        return torch.stack([self.source, self.color, self.output, self.wait > 0,
                            self.wait/self.schedule.ticks, self.best,
                            torch.where(self.output, self.target, 0), self.deposit_only,
                            torch.full_like(self.best, self.schedule.strength)], 1)

    def memory_labels(self):
        """Signed training targets for the first GRU units, in MEMORY_BITS order.

        Which drawer would receive red is known from the original sponge.
        No output-dependent label is available until the replacement appears.
        A delivery-only start has no input color to remember.
        """
        source = 2*self.source.float()-1
        if self.c.single_tray:
            return source[:, None]
        incoming = 2*self.incoming.float()-1
        red = 2*(self.source ^ self.incoming).float()-1
        current = (2*self.color.float()-1)*(self.wait == 0)
        goal = (2*self.target.float()-1)*self.output
        history = self.rehearsal if self.schedule.stage == "deliver" else 1
        return torch.stack((source*history, incoming*history, red*history, current, goal*history), 1)

    def step(self, env, flags):
        c, r = self.c, self.c.reward
        live = ~self.done
        waiting = self.wait > 0
        active = live & ~waiting
        side = (env.xyz[:, 1] < 0).long()
        offset = (env.xyz[:, :2]-self.center[:2]).abs()
        output_offset = ((env.xyz[:, 1]-self.source_y).abs() if c.single_tray
                         else (offset[:, 1]-c.pitch).abs())
        offset[:, 1] = torch.where(self.output, output_offset, offset[:, 1])
        high = env.xyz[:, 2] >= c.base_height+c.lift_height
        loaded = active & env.grasp & env.free
        origin_y = torch.where(self.output, 0., self.source_y)
        at_origin = (env.xyz[:, 1]-origin_y).abs() <= self.bounds[1]
        lifted = loaded & high & at_origin & (offset[:, 0] <= self.bounds[0])
        self.pickup |= lifted & ~self.output
        self.second |= lifted & self.output
        picked = torch.where(self.output, self.second, self.pickup)
        # Fold the return lanes around their centers for symmetric bounds.
        self.carried, over, supported, released = placement(
            offset, footprint(env.sponge[:, 3:], env.half), -self.bounds, self.bounds,
            rim=c.rim, carried=self.carried, carrying=loaded & picked,
            on_base=active & ((flags & TRAY_CONTACT) != 0).any(0),
            clear=((flags & FOREIGN_CONTACT) == 0).all(0))
        speed, spin = self.velocity.split(3, 1)
        distance = (env.ee-env.xyz).norm(dim=1)
        clear = (env.ee-self.center).norm(dim=1) >= c.withdraw
        depositing = active & over & ~self.output
        self.over_machine |= depositing
        self.on_machine |= supported & ~self.output
        self.released |= released & ~self.output
        at_rest = settled(released, distance, speed.norm(dim=1), spin.norm(dim=1), c)
        env.streak = (env.streak+1)*(at_rest & (self.output | clear))
        complete = env.streak >= c.settle_ticks
        self.just_accepted = complete & ~self.output
        self.accepted |= self.just_accepted
        placed = complete & self.output
        correct = placed & (side == self.target)
        self.placed |= placed
        self.correct |= correct
        end = placed | (self.just_accepted & self.deposit_only)
        self.done = self.done | end
        self.finish_tick = torch.where(end, env.tick, self.finish_tick)
        strict = self.schedule.stage in ("rule", "delay")
        env.success = env.success | (self.just_accepted & self.deposit_only) | (correct if strict else placed)

        # Pay only new progress per leg. Neither hovering nor dropping and
        # repeating a grasp can accumulate an unbounded stream of shaping.
        reach = r.reach*torch.exp(-(distance/r.reach_width).square())
        height = ((env.xyz[:, 2]-env.base_z)/(c.base_height+c.lift_height-env.base_z)).clamp(0, 1)
        carry = (1-offset.norm(dim=1)/c.pitch).clamp(0, 1)
        if strict and c.directed_carry:
            goal_y = (1-2*self.target.float())*c.pitch
            distance_xy = torch.hypot(offset[:, 0], env.xyz[:, 1]-goal_y)
            carry = torch.where(self.output, (1-distance_xy/c.pitch).clamp(0, 1), carry)
        progress = reach + env.grasp*r.grip + loaded*(r.lift*height+r.carry*picked*carry)
        if r.set_down:
            # Preserve earned lift credit as the jaws descend and let go.
            # The running maximum prevents farming repeated contact or release.
            low = c.lift_height/(c.lift_height+(env.xyz[:, 2]-env.base_z).clamp_min(0))
            retreat = (distance/c.withdraw).clamp_max(1)
            lowering = r.reach+r.grip+r.lift+r.carry*carry + r.set_down*(low+released*(1+retreat))
            progress = torch.where(depositing, lowering, progress)
        gain = (progress-self.best).clamp_min(0)*active
        self.best = self.best+gain
        credit = placed.float()-self.schedule.strength*(placed & ~correct).float()
        reward = gain + r.deposit*self.just_accepted + r.delivery*credit
        reward -= r.effort*env.actions.square().sum(1)

        # Park the free body far outside the work area on the ground during
        # processing. Reset both linear and angular velocity at each exchange.
        consume = self.just_accepted & ~self.deposit_only
        emit = (self.wait == 1) & clear
        countdown = self.wait-((self.wait > 1) | emit).long()
        self.wait = torch.where(consume, self.schedule.ticks, countdown)
        self.output |= emit
        self.best.masked_fill_(consume, 0.)
        self.carried &= ~consume
        if (consume | emit).any():
            env.xyz[consume] = self.park
            env.xyz[emit] = self.center
            env.sponge[consume | emit, 3:] = self.orientation
            self.velocity[consume | emit] = 0.
            env.streak[consume | emit] = 0
            self.paint(env)
            env.render()
            env.capture_image()
        return reward*live

    def metrics(self):
        main = ~self.rehearsal
        result = dict(stage=self.schedule.stage, delay_ticks=self.schedule.ticks,
                      rule_strength=self.schedule.strength)
        measures = dict(first_pickup=self.pickup, over_machine=self.over_machine,
                        on_machine=self.on_machine, released_at_machine=self.released,
                        machine_deposit=self.accepted,
                        second_pickup=self.second, any_placement=self.placed)
        if self.schedule.stage in ("transfer", "rule", "delay"):
            measures["correct_placement"] = self.correct
        for key, value in measures.items():
            result[key] = value[main].float().mean().item()
        if "correct_placement" in measures and self.placed.any():
            result["destination_accuracy"] = self.correct[self.placed].float().mean().item()
        if self.c.single_tray:
            for i, name in enumerate(("left", "right")):
                rows = main & (self.source == i)
                result[name+"_success"] = self.done[rows].float().mean().item()
                if self.schedule.stage != "deposit":
                    result[name+"_pickup"] = self.second[rows].float().mean().item()
        if self.rehearsal.any():
            result["rehearsal_success"] = self.accepted[self.rehearsal].float().mean().item()
        counts = torch.stack([torch.bincount(self.case[main & mask], minlength=8)
                              for mask in (main, self.placed, self.correct)])
        for i, (n, placed, correct) in enumerate(counts.T.tolist()):
            result[f"case_{i}/trials"] = n
            result[f"case_{i}/placed"] = placed
            if "correct_placement" in result:
                result[f"case_{i}/correct"] = correct
        return result
