"""Independent reference task on the transfer desk, with continued motion.

Truth refers to the current observation (before the proposed action).
A success can be lost. A wrong lift or a closure on a touch is irreversible.
No readout from the policy can change the episode or its requested goal.
"""

import numpy as np

from mini_workbench.transfer.commands import HOLD, TOUCH
from mini_workbench.transfer.desk import Desk, Layout

from .bank import FINAL


class Trial(Desk):
    def __init__(self, layout: Layout, requests: np.ndarray):
        super().__init__(layout, FINAL[requests], width_grip=True)
        self.requests = requests.copy()
        self.requires_prefix = requests >= 8
        self.pending = self.requires_prefix.copy()
        self.item[self.pending] ^= 1
        self.verb[self.pending] = TOUCH
        self.failed = np.zeros(self.n, bool)
        self.complete = np.zeros(self.n, bool)
        self.first = np.zeros(self.n, int)
        self.lost = np.zeros(self.n, bool)
        self.regrasp = np.zeros(self.n, bool)

    def step(self, action, stimulus, magnitude):
        # Desk owns all contact, streak and failure rules. Reuse its win
        # as a current-state label by clearing the latch before each tick.
        previously_free = self.held < 0
        self.win.fill(False)
        super().step(action, stimulus, magnitude)
        self.failed |= self.done & ~self.win
        advance = self.pending & self.win & ~self.failed
        self.item[advance] ^= 1
        self.verb[advance] = HOLD
        self.streak[advance] = 0
        self.complete = self.win & ~self.pending & ~self.failed
        self.pending[advance] = False
        self.done.fill(False)
        prior = self.first > 0
        self.lost |= prior & ~self.complete
        self.regrasp |= prior & previously_free & (self.held >= 0)
        self.first[self.complete & ~prior] = self.tick
        self.win[:] = self.first > 0
