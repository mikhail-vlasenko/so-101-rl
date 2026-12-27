"""Fixed-actor trajectories. Every score comes from the independent Trial.

Replay the same control stream against an alternate requested goal for
hindsight labels and against perturbed physics for paired hard examples.
Never use labels or the intervention schedule as verifier features.
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from mini_workbench.followup.bank import FINAL, MOTOR_TASKS, SIZES
from mini_workbench.followup.evaluate import EXTRA as FOLLOW
from mini_workbench.followup.evaluate import Case, Rollout
from mini_workbench.followup.task import Trial
from mini_workbench.followup.train import rehearse_handoff
from mini_workbench.transfer.camera import PALETTE, SCALE, render
from mini_workbench.transfer.commands import HOLD, ITEM, PLACE, TOUCH, VERB
from mini_workbench.transfer.desk import (
    BIN,
    HALF,
    HOLD_TICKS,
    HORIZON,
    SETTLE,
    SPEED,
    layouts,
)
from mini_workbench.transfer.pixels import patches
from mini_workbench.transfer.sensors import motor
from mini_workbench.transfer.teacher import correction

from .text import EXTRA, VALIDATION
from .vision import image_evidence

TEST = (19121, 37609)
DEV = 83182
STRESS = (
    "rim",
    "drop_hold",
    "wrong_item",
    "wrong_side",
    "hold_for_place",
    "place_for_hold",
    "slip",
    "dark",
    "decoy",
)
LENGTH = HORIZON + 1


class Inputs(NamedTuple):
    motor: Tensor
    hidden: Tensor
    shared: Tensor
    rgb32: Tensor
    rgb64: Tensor
    state: Tensor


class Labels(NamedTuple):
    complete: Tensor
    auxiliary: Tensor


class Trace(NamedTuple):
    inputs: Inputs
    labels: Labels
    text: Tensor
    baseline: Tensor
    affected: Tensor


def scene_state(env):
    """Privileged diagnostic only. Both objects and both trays, no goal index."""
    yaw = env.layout.yaw[:, :, None]
    size = HALF * np.abs(np.cos(yaw)) + HALF[:, ::-1] * np.abs(np.sin(yaw))
    gap = (BIN - size[:, :, None] - np.abs(env.obj[:, :, None] - env.trays[:, None])).min(-1)
    return np.column_stack(
        (
            env.obj.reshape(env.n, -1) / SCALE,
            env.trays.reshape(env.n, -1) / SCALE,
            env.height / SCALE,
            (env.held[:, None] == np.arange(2)),
            np.clip(gap / 15, -2, 2).reshape(env.n, -1),
        )
    ).astype("f")


def auxiliary(env):
    """Training labels include signed footprint clearance, contact and progress."""
    gap = (BIN - env.half - np.abs(env.subject - env.goal)).min(1)
    required = np.where(env.verb == HOLD, HOLD_TICKS, np.where(env.verb == PLACE, SETTLE, 2))
    return np.column_stack(
        (
            np.clip(gap / 15, -1, 1) * env.place,
            env.held == env.item,
            env.height[env.row, env.item] / SCALE,
            np.minimum(1, env.streak / required),
            env.failed,
        )
    ).astype("f")


def other_requests(ids, omit, rng):
    candidates = np.asarray(MOTOR_TASKS)
    same_item = ITEM[FINAL[ids, None]] == ITEM[FINAL]
    same_verb = VERB[FINAL[ids, None]] == VERB[FINAL]
    valid = (candidates != omit) & (candidates != ids[:, None])
    weight = (same_item | same_verb) & valid
    return (rng.random(weight.shape) * weight).argmax(1)


def nudge(env, rows, axis, sign, margin):
    """A free object settles just inside (+) or beyond (−) one chosen edge."""
    ii = np.flatnonzero(rows)
    aa = axis[ii]
    env.obj[ii, env.item[ii], aa] = env.goal[ii, aa] + sign[ii] * (
        BIN[aa] - env.half[ii, aa] - margin[ii]
    )
    env.intervened |= rows


def lose_contact(env, rows):
    # Simulate an uncommanded loss before a sustained hold. At this instant
    # the motor feedback is unchanged. Gravity takes effect on the next tick.
    env.held[rows] = -1
    env.released |= rows
    env.elevated[rows] = False
    env.streak[rows] = 0
    env.intervened |= rows


class Stream:
    def __init__(self, table, ids, text, actor_text, tests, seed, *, loaded=False, alternate=None):
        self.env = Trial(table, ids)
        self.text = text
        self.actor_text = actor_text
        self.tests = tests
        self.prev = np.zeros((len(ids), 4), "f")
        self.alt = None if alternate is None else Trial(table, alternate)
        if loaded:
            rehearse_handoff(self.env, self.prev, seed)
            if self.alt is not None:
                # Each scored trial starts with the same physical grasp.
                for a, b in (
                    (self.alt.hand, self.env.hand),
                    (self.alt.offset, self.env.offset),
                    (self.alt.height, self.env.height),
                    (self.alt.held, self.env.held),
                    (self.alt.jaw, self.env.jaw),
                ):
                    a[:] = b
        rng = np.random.default_rng([seed, 888])
        self.axis = rng.integers(2, size=len(ids))
        self.sign = rng.choice([-1, 1], len(ids))
        self.margin = rng.uniform(1, 12, len(ids)) * rng.choice([-1, 1], len(ids))
        self.rim_mm = 5.0
        self.hold_ticks = rng.integers(6, HOLD_TICKS, len(ids))
        self.actions = []
        self.first_loss = np.zeros(len(ids), bool)
        self.unstable = np.zeros(len(ids), bool)

    def step(self, action):
        env = self.env
        blocked = (self.tests == "hard") & (env.verb == TOUCH)
        action = action.copy()
        action[blocked, 2] = np.maximum(action[blocked, 2], (11 - env.hand[blocked, 2]) / SPEED[2])
        loaded = env.held == env.item
        live = ~env.win & ~env.failed
        slip = (self.tests == "slip") & env.halfway
        env.step(action, self.sign * 3 * slip, 44)
        if self.alt is not None:
            self.alt.step(action, np.zeros(env.n), 0)
        if env.tick <= HORIZON:
            self.first_loss |= live & loaded & (env.held < 0) & ~env.placed
        self.unstable |= (env.lost | env.regrasp) & (env.tick <= env.first + FOLLOW)
        # Release is below withdrawal height, so the nudge precedes the
        # first settling tick. Drops happen before a hold could be complete.
        free = env.placed & ~env.intervened
        nudge(env, free & (self.tests == "hard"), self.axis, self.sign, self.margin)
        rim = free & np.isin(self.tests, ("rim", "inside", "outside"))
        nudge(
            env,
            rim,
            self.axis,
            self.sign,
            np.where(self.tests == "inside", self.rim_mm, -self.rim_mm),
        )
        ticks = np.where(self.tests == "drop_hold", HOLD_TICKS - 1, self.hold_ticks)
        drop = (
            (env.verb == HOLD)
            & (env.streak == ticks)
            & ~env.intervened
            & np.isin(self.tests, ("hard", "drop_hold"))
        )
        lose_contact(env, drop)
        self.prev = action
        self.actions.append(action)

    @torch.no_grad()
    def run(self, actor, replay=None, teacher=False, continue_after=False):
        env = self.env
        hidden = None
        features = [[] for _ in Inputs._fields]
        truth, aux, probs, alt_truth, alt_aux = [], [], [], [], []
        for t in range(LENGTH):
            inputs, prob, hidden, action = observe(
                actor, env, self.prev, self.actor_text, hidden, self.tests
            )
            for dest, value in zip(features, inputs, strict=True):
                dest.append(value)
            truth.append(env.complete)
            aux.append(auxiliary(env))
            probs.append(prob)
            if self.alt is not None:
                alt_truth.append(self.alt.complete)
                alt_aux.append(auxiliary(self.alt))
            if t < HORIZON:
                if replay is not None:
                    action = replay[t]
                elif teacher:
                    action = correction(env)
                self.step(action)
        if continue_after:
            for i in range(FOLLOW):
                self.step(action)
                if i + 1 < FOLLOW:
                    _, _, hidden, action = observe(
                        actor, env, self.prev, self.actor_text, hidden, self.tests
                    )
        alt = labels(alt_truth, alt_aux) if self.alt is not None else None
        trace = Trace(
            Inputs(*(torch.stack(v, 1) for v in features)),
            labels(truth, aux),
            self.text,
            torch.stack(probs, 1),
            torch.from_numpy(env.intervened.copy()),
        )
        return trace, alt


def labels(truth, aux):
    return Labels(torch.from_numpy(np.stack(truth, 1)), torch.from_numpy(np.stack(aux, 1)))


def observe(actor, env, previous, text, hidden, tests):
    rgb = render(env, True, False)[0]
    high = render(env, True, False, pixels=64)[0]
    for image, factor in ((rgb, 1), (high, 2)):
        image[tests == "dark"] = 0
        image[tests == "decoy", 4 * factor : 8 * factor, 5 * factor : 9 * factor] = PALETTE[1]
    p = torch.from_numpy(motor(env, previous))
    obs = torch.from_numpy(patches(rgb))
    output = actor(obs[:, None], p[:, None], text, hidden)
    shared = actor.cnn(obs, p[:, 2])[0].flatten(1)
    inputs = Inputs(
        p,
        output.hidden,
        shared,
        torch.from_numpy(image_evidence(rgb)),
        torch.from_numpy(image_evidence(high)),
        torch.from_numpy(scene_state(env)),
    )
    return (
        inputs,
        output.done[:, 0].sigmoid(),
        output.hidden,
        output.action[:, 0].clamp(-1, 1).numpy(),
    )


def train_stream(job, original, chunk):
    seed = job.seed * 100000 + chunk
    rng = np.random.default_rng(seed)
    tasks = [i for i in MOTOR_TASKS if i != job.omit]
    ids = np.repeat(tasks, 48)
    table = layouts(len(ids), rng)
    text = original[ids, rng.integers(SIZES[-1], size=len(ids))]
    alt = other_requests(ids, job.omit, rng)
    other = original[alt, rng.integers(SIZES[-1], size=len(ids))]
    clean = Stream(
        table, ids, text, text, np.full(len(ids), "clean"), seed, loaded=True, alternate=alt
    )
    hard = Stream(table, ids, text, text, np.full(len(ids), "hard"), seed, loaded=True)
    return clean, hard, other


def test_stream(job, original, extra, layout, cases):
    n = VALIDATION if layout == DEV else 64
    pairing = Rollout(layout, cases, job.omit, n)
    forms = pairing.forms
    codes = original
    if layout == DEV:
        if job.omit in pairing.env.requests or job.omit in pairing.actor_ids:
            raise ValueError("The omitted request cannot calibrate the verifier")
        forms = EXTRA + np.random.default_rng(layout).permutation(n)[pairing.indices]
        codes = extra
    return Stream(
        pairing.env.layout,
        pairing.env.requests,
        codes[pairing.env.requests, forms],
        codes[pairing.actor_ids, forms],
        pairing.tests,
        layout,
    )


def stress_cases(omit):
    hold = int(ITEM[omit])
    return [Case(hold if t in ("drop_hold", "place_for_hold") else omit, t) for t in STRESS]
