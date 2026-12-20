"""Privileged CPU checks. Call Monitor.step once after each MuJoCo substep.

Milestones are one-off bonuses, never scripted actions. Only opening a
relevant, initially closed drawer earns access credit. A placement must
arrive in the jaws, then settle fully on its support with the arm clear.
All durations use the existing lift and machine settings in policy ticks.
"""
from dataclasses import dataclass

import numpy as np

from src.control.robot_spec import EE_SITE_NAME
from src.sim.geometry import FIXED_JAW_NAMES, MOVING_JAW_NAMES, GRASP_MAX_DISTANCE_M, opposed_grip
from .world import Goal, World


@dataclass(frozen=True)
class Result:
    reward: float
    earned: tuple[str, ...]
    success: bool


def _contacts(data, geom):
    """Only active constraints. MuJoCo records both geom orders."""
    others = set()
    for c in data.contact:
        if c.efc_address < 0 or c.dist > 0:
            continue
        if c.geom1 == geom:
            others.add(c.geom2)
        elif c.geom2 == geom:
            others.add(c.geom1)
    return others


class Monitor:
    def __init__(self, world: World, goal: Goal, cfg):
        if goal not in world.goals:
            raise ValueError(f"{goal} unavailable in this scene")
        self.world = world
        self.goal = goal
        self.cfg = cfg
        model, data = world.model, world.data
        self.time = data.time
        self.streak = 0
        self.earned = set()
        self.carried = False
        self.fixed = {model.geom(n).id for n in FIXED_JAW_NAMES}
        self.jaws = self.fixed | {model.geom(n).id for n in MOVING_JAW_NAMES}
        # Mesh contacts on the fingers can hook the handle or accompany a
        # pinch. Only named jaw pads can establish the opposing loads.
        self.fingers = self.jaws | set(np.flatnonzero(model.geom_group == 4))
        self.slide = goal.subject == "drawer"
        if cfg.workbench.closed_m < 0 or cfg.workbench.closed_m >= cfg.lift.drawer.open_m:
            raise ValueError("Drawer closed and open ranges must be disjoint")
        if cfg.workbench.slide_speed <= 0:
            raise ValueError("Drawer speed threshold must be positive")
        stages = []
        needs_access = (not self.slide and
                        "drawer" in (world.sources[goal.subject], goal.destination)
                        and data.joint("drawer_slide").qpos[0] < cfg.lift.drawer.open_m)
        if self.slide or needs_access:
            stages.append("handle")
        if needs_access:
            stages.append("open")
        if not self.slide:
            stages.extend(("touch", "grasp", "lift"))
        if goal.destination:
            stages.extend(("carry", "release"))
        stages.append("complete")
        self.rewards = {s: cfg.workbench.reward[s] for s in stages}
        if any(v < 0 or not np.isfinite(v) for v in self.rewards.values()):
            raise ValueError("Expected finite nonnegative Workbench bonuses")
        self.required = cfg.lift_env.n_substeps * (
            cfg.lift.hold_ticks if goal.relation == "hold" else cfg.lift.machine.settle_ticks)
        if self.required < 1:
            raise ValueError("Hold and settle durations must be positive")

    def _drawer(self, events):
        m, d = self.world.model, self.world.data
        if _contacts(d, m.geom("pull_bar").id) & self.fingers:
            events.add("handle")
        joint = d.joint("drawer_slide")
        opening = joint.qpos[0] >= self.cfg.lift.drawer.open_m
        if opening:
            events.add("open")
        reached = opening if self.goal.relation == "open" else joint.qpos[0] <= self.cfg.workbench.closed_m
        return reached and abs(joint.qvel[0]) <= self.cfg.workbench.slide_speed

    def _object(self, events):
        m, d = self.world.model, self.world.data
        gid = self.world.geom(self.goal.subject)
        others = _contacts(d, gid)
        xyz = d.geom_xpos[gid]
        distance = np.linalg.norm(d.site(EE_SITE_NAME).xpos-xyz)
        touch = bool(others & self.fingers)
        if touch:
            events.add("touch")
        grip = (touch and distance < GRASP_MAX_DISTANCE_M
                and opposed_grip(m, d, gid, self.jaws, self.fixed))
        if grip:
            events.add("grasp")
        free = grip and not (others-self.fingers)
        lifted = free and xyz[2] >= self.cfg.lift_env.target_height
        if lifted:
            events.add("lift")
        if self.goal.relation == "hold":
            return lifted

        target = self.world.supports[self.goal.destination]
        delta = xyz-target.center(m, d)
        # World-space half extents include tilt. All supports stay axis aligned.
        extent = abs(d.geom_xmat[gid].reshape(3, 3)) @ m.geom_size[gid]
        # A corner can brush the rim while the object rotates into place.
        # Forget carriage only when the center actually leaves the receptacle.
        xy = delta[:2]
        if (xy < target.low).any() or (xy > target.high).any():
            self.carried = False
            return False
        # Allow submillimetre compression against a wall during soft contact.
        tolerance = .0005 if target.rim else 0.
        if (xy-extent[:2]+tolerance < target.low).any() or (xy+extent[:2]-tolerance > target.high).any():
            return False
        if free and delta[2]-extent[2] >= target.rim:
            self.carried = True
            events.add("carry")
        # Floor support is mandatory. Contact with the same tray's walls
        # is harmless, whereas a jaw or another object invalidates release.
        base = m.geom(target.geom).id
        if not self.carried or base not in others:
            return False
        if any(m.geom_bodyid[g] != m.geom_bodyid[base] for g in others):
            return False
        events.add("release")
        c = self.cfg.lift.machine
        velocity = d.joint(int(m.body_jntadr[m.geom_bodyid[gid]])).qvel
        return (distance >= c.withdraw and np.linalg.norm(velocity[:3]) < c.speed
                and np.linalg.norm(velocity[3:]) < c.spin)

    def step(self):
        """Return incremental credit. Repeated reads cannot advance a hold."""
        dt = self.world.model.opt.timestep
        now = self.world.data.time
        if abs(now-self.time-dt) > 1e-9:
            raise ValueError("Check every physics step exactly once")
        self.time = now
        if "complete" in self.earned:
            return Result(0., (), True)
        events = set()
        if self.slide:
            reached = self._drawer(events)
        else:
            if "open" in self.rewards:
                self._drawer(events)
            reached = self._object(events)
        self.streak = self.streak+1 if reached else 0
        if self.streak >= self.required:
            events.add("complete")
        new = tuple(s for s in self.rewards if s in events and s not in self.earned)
        self.earned.update(new)
        return Result(sum(self.rewards[s] for s in new), new, "complete" in self.earned)
