"""Twenty-four single requests on the existing variable-grip desk.

Keep the first eight commands and their scorer unchanged. For new outcomes
reuse contact, lift, release, failure and streak tracking. Virtual targets
only affect the judge and corrective labels. Both physical trays remain
visible in exactly the same locations regardless of the instruction.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from mini_workbench.followup.task import Trial
from mini_workbench.transfer.commands import ITEM as ORIGINAL_ITEM
from mini_workbench.transfer.commands import TARGET
from mini_workbench.transfer.desk import LIFT, OPEN, SETTLE, SPEED, length
from mini_workbench.transfer.teacher import correction

CACHE = Path("outputs/everyday")
# Share text embeddings with the original study, never its trained actors.
RUN = CACHE / "clean"
OUT = RUN / "tables"
# Within a directional family, sponge left/right then brick left/right.
# Non-directional families have sponge then brick.
ACTIONS = ("hold", "place", "touch", "hover", "grip", "carry", "return", "front", "beside")
DIRECTIONAL = ("place", "carry", "beside")
INTENTS = tuple(
    (verb, item, side)
    for verb in ACTIONS
    for item in (0, 1)
    for side in ((0, 1) if verb in DIRECTIONAL else (-1,))
)
TASKS = tuple(range(len(INTENTS)))
CORE = tuple(range(8))
VERB = np.array([v for v, _, _ in INTENTS])
ITEM = np.array([i for _, i, _ in INTENTS])
SIDE = np.array([s for _, _, s in INTENTS])
NAMES = tuple(
    "_".join([v, ("sponge", "brick")[i]] + ([("left", "right")[s]] if s >= 0 else []))
    for v, i, s in INTENTS
)
# Reuse the corresponding physical task from the original desk.
PROXY = np.array(
    [
        i if v in ("hold", "grip") else i + 6 if v in ("touch", "hover") else 2 + i * 2 + max(0, s)
        for v, i, s in INTENTS
    ]
)
FRONT = np.array([0, -148], dtype="f")
BESIDE = 96
QUIET = 8


def withheld(omit, rotated=False):
    item = ORIGINAL_ITEM[omit]
    side = TARGET[omit]
    if rotated:
        # Place stays unseen. Carry leaves out the other object on the
        # same side. Beside leaves out the same object on the opposite side.
        return (ITEM == (item ^ (VERB == "carry"))) & (SIDE == (side ^ (VERB == "beside")))
    return (ITEM == item) & (SIDE == side)


def supported(wide, omit, rotated=False):
    missing = withheld(omit, rotated)
    return tuple(i for i in (TASKS if wide else CORE) if not missing[i])


class Everyday(Trial):
    def __init__(self, layout, requests):
        # Keep randomized physical poses. Both collection and evaluation
        # render the same unaugmented scene, including in tracked replays.
        layout = replace(layout, light=np.ones_like(layout.light), clutter=layout.clutter[:, :0])
        super().__init__(layout, PROXY[requests])
        self.requests = requests.copy()
        verb = VERB[requests]
        self.hover = verb == "hover"
        self.grip = verb == "grip"
        self.carry = verb == "carry"
        self.restore = verb == "return"
        self.front = verb == "front"
        self.beside = verb == "beside"
        self.anchor = layout.items[self.row, 1 - self.item].copy()

    @property
    def goal(self):
        target = super().goal
        target[self.restore] = self.start_xy[self.restore]
        target[self.front] = FRONT
        target[self.beside] = self.anchor[self.beside]
        target[self.beside, 0] += BESIDE * (2 * self.side[self.beside] - 1)
        return target

    def inside(self):
        valid = super().inside()
        error = np.abs(self.subject - self.goal)
        valid[self.restore] = length(error[self.restore]) <= 16
        valid[self.beside] = (error[self.beside] <= 15).all(1)
        valid[self.front] = (error[self.front] <= [28, 8]).all(1)
        return valid

    def condition(self, settled, hold, touch):
        good, required = super().condition(settled, hold, touch)
        z = self.hand[:, 2]
        dist = length(self.subject - self.hand[:, :2])
        correct = self.held == self.item
        # Hovering must never contact either object. Static grips may
        # approach from above, but lifting after contact is disqualifying.
        any_near = length(self.obj - self.hand[:, None, :2]).min(1) < 16
        self.failed |= self.hover & any_near & (z <= 9)
        self.failed |= self.grip & (self.held >= 0) & (z > 15)
        self.failed |= self.carry & self.released
        shifted = length(self.obj[self.row, 1 - self.item] - self.anchor) > QUIET
        self.failed |= self.beside & shifted
        good[self.hover] = ((dist < 16) & (z >= 38) & (z <= 62) & (self.jaw >= OPEN))[self.hover]
        good[self.grip] = (correct & (z <= 12))[self.grip]
        good[self.carry] = (correct & (z >= LIFT) & self.inside())[self.carry]
        required[self.hover | self.grip | self.carry] = SETTLE
        return good, required


def guide(env: Everyday):
    action = correction(env)
    loaded = env.held == env.item
    action[env.hover, 2] = (50 - env.hand[env.hover, 2]) / SPEED[2]
    low = env.grip & loaded
    action[low, :3] = 0
    over = env.carry & loaded
    action[over, 2] = (103 - env.hand[over, 2]) / SPEED[2]
    action[over, 3] = -1
    action[over & env.elevated, :2] = ((env.goal - env.subject) / SPEED[:2])[over & env.elevated]
    return np.clip(action, -1, 1)
