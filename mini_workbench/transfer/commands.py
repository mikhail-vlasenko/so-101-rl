"""Desk instruction splits. Order is shared by all caption and physical probes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("outputs/transfer")
ITEMS = ("sponge", "brick")
SIDES = ("left", "right")
COLORS = ("red", "green")
DESTINATIONS = SIDES + COLORS
# Command order is two holds, four side placements, two touches and four color placements.
HOLD = 0
PLACE = 1
TOUCH = 2
VERBS = ("hold", "place", "touch")
TRAIN_FORMS = 5
DEV = 5
FINAL = (6, 7)
TEMPLATES = (
    (
        "Pick up the {item}.",
        "Hold the {item}.",
        "Grab the {item} and lift it.",
        "Raise the {item}.",
        "Grasp the {item} and keep holding it.",
        "Lift up the {item}, please.",
        "Can you get the {item} off the table for me?",
        "Keep the {item} suspended between your fingers.",
    ),
    (
        "Put the {item} in the {target} tray.",
        "Move the {item} to the {target} bin.",
        "Drop the {item} into the {target} tray.",
        "Pick up the {item} and leave it in the {target} tray.",
        "Place the {item} in the {target} container.",
        "Take the {item} over to the {target} bin.",
        "The {target} tray is where I want the {item} to end up.",
        "Would you send the {item} to the {target} receptacle?",
    ),
    (
        "Touch the {item}.",
        "Tap the {item}.",
        "Make contact with the {item}.",
        "Reach for the {item} with open fingers.",
        "Gently touch the {item} without gripping it.",
        "Give the {item} a tap.",
        "Rest your fingertips on the {item}.",
        "Go down to the {item} but leave it where it is.",
    ),
)


@dataclass(frozen=True)
class Command:
    verb: int
    item: int
    target: int = -1

    @property
    def name(self) -> str:
        return (
            ITEMS[self.item]
            + "_"
            + (VERBS[self.verb] if self.target < 0 else DESTINATIONS[self.target])
        )

    def prompt(self, form: int) -> str:
        target = DESTINATIONS[self.target] if self.target >= 0 else ""
        return TEMPLATES[self.verb][form].format(item=ITEMS[self.item], target=target)


COMMANDS = (
    tuple(Command(HOLD, i) for i in range(2))
    + tuple(Command(PLACE, i, d) for i in range(2) for d in range(2))
    + tuple(Command(TOUCH, i) for i in range(2))
    + tuple(Command(PLACE, i, d) for i in range(2) for d in range(2, 4))
)
VERB = np.array([c.verb for c in COMMANDS])
ITEM = np.array([c.item for c in COMMANDS])
TARGET = np.array([c.target for c in COMMANDS])
SIDE_TASKS = tuple(i for i, c in enumerate(COMMANDS) if c.verb != TOUCH and c.target < 2)
COLOR_TASKS = tuple(i for i, c in enumerate(COMMANDS) if c.target < 0 or c.target >= 2)
OMISSIONS = tuple(i for i in SIDE_TASKS if VERB[i] == PLACE)
PROMPTS = np.array([[c.prompt(f) for f in range(len(TEMPLATES[0]))] for c in COMMANDS])
BITS = np.concatenate(
    (
        np.eye(len(VERBS))[VERB],
        np.eye(len(ITEMS))[ITEM],
        np.eye(len(DESTINATIONS) + 1)[TARGET, :-1],
    ),
    axis=1,
).astype(np.float32)
