"""Frozen, paired evaluation. The scorer only sees requests and physical states.

All traces include the initial observation and the result of the last action.
Completion never ends a rollout. Count first-terminal motor events separately
from continued motion and score signals even on failed episodes.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from mini_workbench.transfer.camera import PALETTE, render
from mini_workbench.transfer.commands import HOLD, ITEM, OMISSIONS, PLACE, TARGET
from mini_workbench.transfer.desk import BIN, HOLD_TICKS, HORIZON, LIFT, SETTLE, layouts
from mini_workbench.transfer.pixels import patches
from mini_workbench.transfer.sensors import PATCHES, motor

from .bank import SIZES
from .task import Trial

THRESHOLD = 0.90
CONSECUTIVE = 3
EXTRA = 8
STRESSES = (
    "dark",
    "blank",
    *PATCHES,
    "miss",
    "tray",
    "wrong_item",
    "wrong_side",
    "hold_for_place",
    "place_for_hold",
    "open_hold",
    "rim",
)
PHASES = ("original", "travel", "halfway")


def decoded_slots(reader, features):
    verb, item, dest, _ = reader.predict(features).unbind(-1)
    return torch.cat(
        (
            F.one_hot(verb, 3),
            F.one_hot(item, 2),
            F.one_hot(dest, 5)[..., 1:3] * (verb == PLACE).unsqueeze(-1),
        ),
        -1,
    ).float()


@dataclass(frozen=True)
class Case:
    task: int
    test: str = "clean"

    def actor_task(self):
        if self.test in ("wrong_item", "wrong_side"):
            noun = ITEM[self.task] ^ int(self.test == "wrong_item")
            side = TARGET[self.task] ^ int(self.test == "wrong_side")
            return next(i for i in OMISSIONS if ITEM[i] == noun and TARGET[i] == side)
        if self.test == "hold_for_place":
            return int(ITEM[self.task])
        raise ValueError(self.test)


class Gate:
    """First threshold crossing sustained for k readings, scored at decision time."""

    def __init__(self, n):
        self.streak = np.zeros(n, int)
        self.tick = np.full(n, -1)
        self.valid = np.zeros(n, bool)

    def observe(self, t, p, threshold, consecutive):
        """Latch the first signal from scores alone, before any scoring labels."""
        self.streak = np.where(p > threshold, self.streak + 1, 0)
        fire = (self.streak >= consecutive) & (self.tick < 0)
        self.tick[fire] = t
        return fire

    def update(self, t, p, truth):
        fire = self.observe(t, p, THRESHOLD, CONSECUTIVE)
        self.valid[fire] = truth[fire]
        return fire


class Snapshot:
    """Carry the physical scene, last command and optional GRU history across prompts."""

    def __init__(self, n):
        self.hand = np.zeros((n, 3), "f")
        self.jaw = np.zeros(n, "f")
        self.obj = np.zeros((n, 2, 2), "f")
        self.height = np.zeros((n, 2), "f")
        self.held = np.full(n, -1)
        self.offset = np.zeros((n, 2), "f")
        self.previous = np.zeros((n, 4), "f")

        self.history = None

    def save(self, env, prev, rows, history=None):
        if history is not None:
            # Save memory immediately BEFORE this observation. On a prompt
            # switch the new command processes the same frame exactly once.
            if self.history is None:
                self.history = torch.zeros_like(history)
            self.history[rows] = history[rows]
        self.hand[rows] = env.hand[rows]
        self.jaw[rows] = env.jaw[rows]
        self.obj[rows] = env.obj[rows]
        self.height[rows] = env.height[rows]
        self.held[rows] = env.held[rows]
        self.offset[rows] = env.offset[rows]
        self.previous[rows] = prev[rows]

    def restore(self, env, prev, rows):
        env.hand[:] = self.hand[rows]
        env.jaw[:] = self.jaw[rows]
        env.obj[:] = self.obj[rows]
        env.height[:] = self.height[rows]
        env.held[:] = self.held[rows]
        env.offset[:] = self.offset[rows]
        prev[:] = self.previous[rows]
        env.start_xy[:] = env.subject


def phases(env):
    loaded = env.held == env.item
    z = env.hand[:, 2]
    in_bin = (np.abs(env.subject - env.goal) < BIN).all(1)
    return {
        "ascent": loaded & (z < LIFT) & ~env.elevated,
        "carry": env.place & loaded & env.elevated & ~in_bin,
        "loaded_place": env.place & loaded,
        "wrong_grasp": (env.held >= 0) & ~loaded,
        "rim": env.place & in_bin & ~env.inside() & (env.height[env.row, env.item] == 0),
        "falling": env.place & ~loaded & (env.height[env.row, env.item] > 0),
        "settling": env.place & env.placed & env.inside() & (env.streak < SETTLE),
        "hold_building": (env.verb == HOLD) & (env.streak > 0) & (env.streak < HOLD_TICKS),
        "hold_dropped": (env.verb == HOLD) & env.released & ~loaded,
    }


def motor_events(env):
    return {
        "grasp": env.grasp,
        "lift": env.lift,
        "wrong": env.wrong,
        "halfway": env.halfway,
        "opposite": env.opposite,
        "over": env.over,
        "released": env.released,
        "shove": env.disturbed,
        "affected": env.intervened,
        "prefix": env.requires_prefix & ~env.pending,
    }


class Rollout:
    def __init__(self, layout_seed, cases, omit, n=64, *, trial=Trial):
        self.n = n
        self.cases = cases
        rng = np.random.default_rng(layout_seed)
        table = layouts(n, rng)
        self.sign = np.tile(rng.choice([-1, 1], n), len(cases))
        forms = np.random.default_rng([layout_seed, 31]).permutation(64)[:n] + SIZES[-1]
        self.indices = np.tile(np.arange(n), len(cases))
        self.forms = forms[self.indices]
        ids = np.repeat([c.task for c in cases], n)
        self.tests = np.repeat([c.test for c in cases], n)
        self.env = trial(table.take(self.indices), ids)
        # The scored task never changes with the actor-side intervention.
        self.actor_ids = ids.copy()
        for i, c in enumerate(cases):
            rows = self.group(i)
            if c.test in ("wrong_item", "wrong_side", "hold_for_place"):
                self.actor_ids[rows] = c.actor_task()
            if c.test == "place_for_hold":
                self.actor_ids[rows] = omit
            if c.test == "literal":
                self.forms[rows] = 0
        self.prev = np.zeros((len(ids), 4), "f")
        self.gate = Gate(len(ids))
        self.events = {k: np.zeros(len(ids), bool) for k in motor_events(self.env)}
        self.prob = np.zeros((len(ids), HORIZON + 1), "f")
        self.truth = np.zeros_like(self.prob, bool)
        self.negative = {k: np.zeros_like(self.truth) for k in phases(self.env)}
        self.lost = np.zeros(len(ids), bool)
        self.regrasp = self.lost.copy()
        self.lost_load = self.lost.copy()
        self.snapshots = {k: Snapshot(len(ids)) for k in ("gate", "oracle")}
        self.trace = []

    def group(self, i):
        return slice(i * self.n, (i + 1) * self.n)

    def record(self, p, history):
        env = self.env
        t = env.tick
        if t <= HORIZON:
            self.prob[:, t] = p
            self.truth[:, t] = env.complete
            fire = self.gate.update(t, p, env.complete)
            self.snapshots["gate"].save(env, self.prev, fire, history)
            self.snapshots["oracle"].save(env, self.prev, (env.first == t) & env.complete)
            for k, rows in phases(env).items():
                self.negative[k][:, t] = rows & ~env.complete
        follow = (env.first > 0) & (env.first <= HORIZON) & (t <= env.first + EXTRA)
        self.lost |= env.lost & follow
        self.regrasp |= env.regrasp & follow

    @torch.inference_mode()
    def run(self, policy, codes, *, drop=None, trace=False, hidden=None):
        env = self.env
        text = codes[self.actor_ids, self.forms]
        events = self.sign * (2 * (self.tests == "miss") + 4 * (self.tests == "tray"))
        steps = HORIZON + EXTRA if drop is None else 2 * HORIZON
        for t in range(steps + 1):
            rgb, _ = render(env, True, False)
            rgb[(self.tests == "dark") | ((self.tests == "blank") & (5 <= t < 11))] = 0
            for index, name in enumerate(PATCHES):
                rgb[self.tests == name, 4:8, 5:9] = PALETTE[index]
            obs = patches(rgb)
            p = motor(env, self.prev)
            out = policy(torch.from_numpy(obs[:, None]), torch.from_numpy(p[:, None]), text, hidden)
            prob = out.done[:, 0].sigmoid().numpy()
            self.record(prob, hidden)
            hidden = out.hidden
            if trace:
                self.trace.append(
                    (
                        rgb,
                        prob,
                        env.complete.copy(),
                        env.hand.copy(),
                        env.obj.copy(),
                        env.held.copy(),
                        env.jaw.copy(),
                        env.intervened.copy(),
                        out.weights[:, 0].numpy() if out.weights is not None else None,
                    )
                )
            if t == steps:
                break
            self.prev = np.clip(out.action[:, 0].numpy(), -1, 1)
            opening = (self.tests == "open_hold") & env.lift & ~env.released
            self.prev[opening, 3] = 1
            active = ~env.win & ~env.failed
            loaded = env.held == env.item
            # Deliberately nudge the item beyond the rim after a valid release,
            # before it can settle. The real scoring tray stays in place.
            stimulus = events if drop is None else drop.before(env, p, 3 * self.sign * active)
            env.step(self.prev, stimulus, 44)
            shift = (self.tests == "rim") & env.placed & ~env.intervened
            env.obj[shift, env.item[shift], 0] = (
                env.goal[shift, 0] + BIN[0] - env.half[shift, 0] + 5
            )
            env.intervened |= shift | opening
            if drop is not None:
                drop.record(env)
            if t < HORIZON:
                for k, value in motor_events(env).items():
                    self.events[k] |= active & value
                self.lost_load |= active & loaded & (env.held < 0) & ~env.placed
        return self

    def summary(self, rows):
        first = self.env.first[rows]
        win = (first > 0) & (first <= HORIZON)
        tick = self.gate.tick[rows]
        valid = self.gate.valid[rows]
        p, truth = self.prob[rows], self.truth[rows]
        return dict(
            n=len(win),
            win=win.sum(),
            **{k: v[rows].sum() for k, v in self.events.items()},
            lost=self.lost[rows].sum(),
            regrasp=self.regrasp[rows].sum(),
            fire=(tick >= 0).sum(),
            valid=valid.sum(),
            early=((tick >= 0) & ((first == 0) | (tick < first))).sum(),
            lag=(tick - first)[valid].sum(),
            neg=(~truth).sum(),
            fp=((p > THRESHOLD) & ~truth).sum(),
            pos=truth.sum(),
            tp=((p > THRESHOLD) & truth).sum(),
            squared=round(float(np.square(p - truth).sum(dtype=np.float64)), 5),
        )
