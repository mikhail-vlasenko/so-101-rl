"""Batched incremental Cartesian arm proxy. Distances are millimetres.

Each 15 Hz tick commands three bounded translations and jaw velocity. The
planar object footprints have random, fixed yaw. Contact is kinematic. A
closure must overlap the object, approach low enough and cross the gripping
aperture. A loaded jaw stalls. Low lateral sweeps can shove a free item.
Losing a grasp invalidates an earlier carry. This proxy omits arm kinematics,
inertia, grasp torques and compliant contacts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .commands import HOLD, ITEM, PLACE, TARGET, TOUCH, VERB

SPEED = np.array([30, 30, 22], np.float32)
LOW = np.array([-180, -155, 0], np.float32)
HIGH = np.array([180, 196, 145], np.float32)
HALF = np.array([[30, 20], [36, 16]], np.float32)
BIN = np.array([51, 46], np.float32)
# Rendered finger centers at full closure and the additional half-opening in mm.
FINGER_BASE = 10
FINGER_TRAVEL = 30
FINGER_HALF = 6
GRIP_RADIUS = 17
CLOSED = 0.42
OPEN = 0.70
LIFT = 78
SETTLE = 6
HOLD_RADIUS = 55
HOLD_TICKS = 15
HORIZON = 40
HOME = np.array([0, -20, 138], np.float32)


@dataclass
class Layout:
    items: np.ndarray
    yaw: np.ndarray
    trays: np.ndarray  # left then right
    red: np.ndarray  # physical index of red tray
    start: np.ndarray
    light: np.ndarray
    clutter: np.ndarray

    def take(self, rows: np.ndarray) -> Layout:
        return Layout(
            self.items[rows],
            self.yaw[rows],
            self.trays[rows],
            self.red[rows],
            self.start[rows],
            self.light[rows],
            self.clutter[rows],
        )


def layouts(n: int, rng: np.random.Generator) -> Layout:
    """Stratify object and tray order independently of the commands."""
    order = rng.permutation(n)
    near = order % 2
    red = (order // 2) % 2
    xy = rng.uniform([-44, -13], [44, 13], (n, 2, 2))
    xy[:, :, 1] += np.where(near[:, None] == np.arange(2), -61, 35)
    yaw = rng.uniform(-0.53, 0.53, (n, 2))
    trays = rng.uniform([-21, -12], [21, 12], (n, 2, 2))
    trays += np.array([[-108, 148], [108, 148]])
    start = HOME + rng.uniform([-16, -6, -6], [16, 6, 6], (n, 3))
    light = rng.uniform(0.75, 1.15, (n, 1, 1, 1))
    clutter = rng.uniform([-170, -145], [170, 185], (n, 4, 2))
    return Layout(
        xy.astype("f"),
        yaw.astype("f"),
        trays.astype("f"),
        red,
        start.astype("f"),
        light.astype("f"),
        clutter.astype("f"),
    )


def length(xy: np.ndarray) -> np.ndarray:
    return np.sqrt((xy * xy).sum(-1))


class Desk:
    def __init__(
        self,
        layout: Layout,
        ids: np.ndarray,
        strict_hold: bool = False,
        *,
        width_grip: bool = False,
    ):
        self.width_grip = width_grip
        self.strict_hold = strict_hold or width_grip
        self.layout = layout
        self.ids = ids
        self.n = len(ids)
        self.row = np.arange(self.n)
        self.item = ITEM[ids]
        self.verb = VERB[ids]
        self.place = self.verb == PLACE
        target = TARGET[ids]
        self.side = np.where(target >= 2, layout.red ^ (target % 2), np.maximum(target, 0))
        self.trays = layout.trays.copy()
        self.start_xy = layout.items[self.row, self.item].copy()
        self.obj = layout.items.copy()
        c = np.abs(np.cos(layout.yaw))[:, :, None]
        s = np.abs(np.sin(layout.yaw))[:, :, None]
        self.half = (c * HALF + s * HALF[:, ::-1])[self.row, self.item]
        # Contact is a property of each physical body, independent of the command.
        # At these yaws the line through the center along the closing axis
        # crosses both long edges. Its half-chord sets the loaded jaw aperture.
        if width_grip:
            chord = HALF[:, 1] / c[:, :, 0]
            self.stall = (chord + FINGER_HALF - FINGER_BASE) / FINGER_TRAVEL
            self.radius = np.minimum(GRIP_RADIUS, 0.75 * chord)
        else:
            self.stall = np.full_like(layout.yaw, CLOSED)
            self.radius = np.full_like(layout.yaw, GRIP_RADIUS)
        self.drop_progress = np.zeros(self.n, "f")
        self.hand = layout.start.copy()
        self.jaw = np.ones(self.n, "f")
        self.held = np.full(self.n, -1)
        self.offset = np.zeros((self.n, 2), "f")
        self.height = np.zeros((self.n, 2), "f")
        self.tick = 0
        self.done = np.zeros(self.n, bool)
        self.win = np.zeros(self.n, bool)
        self.wrong = np.zeros(self.n, bool)
        self.disturbed = np.zeros(self.n, bool)
        self.grasp = np.zeros(self.n, bool)
        self.lift = np.zeros(self.n, bool)
        self.elevated = np.zeros(self.n, bool)
        self.halfway = np.zeros(self.n, bool)
        self.opposite = np.zeros(self.n, bool)
        self.over = np.zeros(self.n, bool)
        self.center = np.zeros(self.n, bool)
        self.carried = np.zeros(self.n, bool)
        self.placed = np.zeros(self.n, bool)
        self.released = np.zeros(self.n, bool)
        self.attempts = np.zeros(self.n, int)
        self.empty = np.zeros(self.n, bool)
        self.streak = np.zeros(self.n, int)
        self.intervened = np.zeros(self.n, bool)

    @property
    def goal(self) -> np.ndarray:
        return self.trays[self.row, self.side]

    @property
    def subject(self) -> np.ndarray:
        return self.obj[self.row, self.item]

    def inside(self) -> np.ndarray:
        return (np.abs(self.subject - self.goal) + self.half <= BIN).all(1)

    def step(self, action: np.ndarray, stimulus: np.ndarray, magnitude: float) -> None:
        """Stimuli ±1 shift, ±2 reject first grasp, ±3 slip, ±4 relocate tray."""
        active = ~self.done
        self.tick += 1
        before = self.hand.copy()
        prev = self.jaw.copy()
        cmd = np.clip(action, -1, 1) * active[:, None]
        self.hand[:] = np.clip(self.hand + cmd[:, :3] * SPEED, LOW, HIGH)
        self.jaw[:] = np.clip(prev + 0.41 * cmd[:, 3], 0, 1)
        z = self.hand[:, 2]
        xy = self.hand[:, :2]
        available = active & ~self.intervened
        kind = np.abs(stimulus)
        shift = available & (kind == 1) & (self.tick == 4)
        move = available & self.place & (kind == 4) & (self.held == self.item) & (z >= LIFT)
        self.intervened |= shift | move
        self.obj[shift, self.item[shift], 0] += magnitude * stimulus[shift]
        self.trays[move, self.side[move], 0] += np.sign(stimulus[move]) * magnitude
        free = self.held < 0
        # Cheap flat-table collision: a low sweep nudges loose items. Ignore
        # small alignment corrections and upright approach from above.
        delta = xy - before[:, :2]
        dist = length(self.obj - xy[:, None])
        shove = active & (before[:, 2] < 19) & (z < 19) & (length(delta) > 8)
        pushed = shove[:, None] & (dist < 29) & (dist > 12) & (self.height == 0)
        self.obj += (pushed[:, :, None] * delta[:, None]) * 0.65
        np.clip(self.obj, LOW[:2], HIGH[:2], out=self.obj)
        # The sweep can change both which item is nearest and whether it is reachable.
        dist = length(self.obj - xy[:, None])
        closest = dist.argmin(1)
        stall = self.stall[self.row, closest]
        closing = active & free & (prev > stall) & (self.jaw <= stall)
        self.attempts += closing
        can = (
            closing
            & (z <= 12)
            & (dist[self.row, closest] < self.radius[self.row, closest])
            & (self.height[self.row, closest] == 0)
        )
        reject = can & ~self.intervened & (np.abs(stimulus) == 2)
        self.intervened |= reject
        can &= ~reject
        self.empty |= closing & ~can
        self.held[can] = closest[can]
        self.offset[can] = self.obj[can, closest[can]] - xy[can]
        loaded = active & (self.held >= 0)
        aperture = self.stall[self.row, self.held]
        self.jaw[loaded] = np.maximum(self.jaw[loaded], aperture[loaded])
        self.obj[loaded, self.held[loaded]] = xy[loaded] + self.offset[loaded]
        self.height[active] = np.maximum(0, self.height[active] - 24)
        self.height[loaded, self.held[loaded]] = z[loaded]
        correct = loaded & (self.held == self.item)
        self.grasp |= correct
        self.elevated |= correct & (z >= LIFT)
        self.lift |= self.elevated
        self.wrong |= loaded & ~correct & (z >= 50)
        error = np.abs(self.subject - self.goal)
        above = self.inside()
        in_bin = (error < BIN).all(1)
        traveling = correct & self.place & (z >= 24)
        self.center |= traveling & in_bin
        self.carried |= traveling & self.elevated & above
        self.over |= self.carried
        sign = self.side * 2 - 1
        progress = (
            (self.subject[:, 0] - self.start_xy[:, 0])
            * sign
            / np.maximum(1, np.abs(self.goal[:, 0] - self.start_xy[:, 0]))
        )
        self.halfway |= traveling & (progress >= 0.5)
        self.opposite |= traveling & (progress <= -0.5)
        ready = (self.drop_progress == 0) | (progress >= self.drop_progress)
        slip = correct & self.place & available & (kind == 3) & (z >= 60) & ready
        self.intervened |= slip
        release_at = aperture + (OPEN - CLOSED) if self.width_grip else OPEN
        release = loaded & ((self.jaw >= release_at) | slip)
        self.released |= release & correct
        self.placed[release] = (correct & self.lift & self.carried & above & ~slip & (z <= 52))[
            release
        ]
        self.placed[can] = False
        self.carried[release] = False
        self.elevated[release] = False
        self.held[release] = -1
        # The variable-width study loses contact at the end of this step.
        # The next motor command determines closure, with no injected jaw jump.
        if not self.width_grip:
            self.jaw[slip] = 0
        self.obj[slip, self.item[slip], 0] += np.sign(stimulus[slip]) * magnitude * 0.5
        other = 1 - self.item
        self.disturbed |= (
            length(self.obj[self.row, other] - self.layout.items[self.row, other]) >= 30
        )
        settled = self.placed & above & (self.height[self.row, self.item] == 0) & (z >= 65)
        hold = (self.verb == HOLD) & correct & ~release & (z >= LIFT)
        touch = (
            (self.verb == TOUCH) & (length(self.subject - xy) < 16) & (z <= 9) & (self.jaw >= OPEN)
        )
        # The direct 3D task uses a 55 mm lateral corridor
        # and one second at 15 Hz. Its tray axis maps to X on this desk.
        if self.strict_hold:
            hold &= np.abs(self.subject[:, 0]) <= HOLD_RADIUS
        good, required = self.condition(settled, hold, touch)
        self.streak[active] = np.where(good[active], self.streak[active] + 1, 0)
        self.win |= (self.streak >= required) & ~self.wrong
        self.done |= self.win | self.wrong | ((self.verb == TOUCH) & closing)

    def condition(self, settled, hold, touch):
        good = (self.place & settled) | hold | touch
        required = np.where(self.verb == TOUCH, 2, SETTLE)
        if self.strict_hold:
            required[self.verb == HOLD] = HOLD_TICKS
        return good, required
