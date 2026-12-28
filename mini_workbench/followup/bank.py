"""Synthetic paired instructions. Split entire sentence frames before expansion.

Commands 0..7 use the transfer desk's side, hold and touch order. 8..9 require
touching the other item before holding the named one. 10..13 are text-only
red/blue bin requests. Neutral physical trays have no color correspondence.
"""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch

from mini_workbench.transfer.commands import COMMANDS, ROOT
from mini_workbench.transfer.phrases import BGE, BGE_REVISION, encode

CACHE = Path("outputs/followup")
OUT = Path("research/language_followup")
MOTOR_TASKS = tuple(range(10))
FINAL = np.array([*range(8), 0, 1])
NAMES = tuple(c.name for c in COMMANDS[:8]) + (
    "tap_brick_hold_sponge",
    "tap_sponge_hold_brick",
    "sponge_red",
    "sponge_blue",
    "brick_red",
    "brick_blue",
)
# Supervision for the offline probe only. The policy never parses these columns.
LABELS = torch.tensor(
    [
        (c.verb, c.item, c.target + 1, int(i in (8, 9)))
        for i, c in enumerate([*COMMANDS[:8], *COMMANDS[:2], *COMMANDS[8:]])
    ]
)
SIZES = (2, 24, 240)
TRAIN = (
    (
        "lift the {x}",
        "pick up the {x} and keep it up",
        "hold the {x} above the desk",
        "grab the {x} and raise it",
        "keep the {x} in the air",
        "take the {x} off the worktop",
        "give the {x} a lift",
        "grasp the {x} without putting it down",
        "hoist the {x}",
        "bring the {x} up between your fingers",
        "lift the {x} instead of just tapping it",
        "don't drop the {x} into a bin. Hold it up",
    ),
    (
        "put the {x} in the {d}",
        "take the {x} over to the {d}",
        "leave the {x} inside the {d}",
        "move the {x} into the {d}",
        "drop the {x} in the {d}",
        "use the {d} for the {x}",
        "pick up the {x} and deposit it in the {d}",
        "send the {x} to the {d}",
        "place the {x} in the {d}",
        "fill the {d} with the {x}",
        "don't just hold the {x}. Set it in the {d}",
        "deliver the {x} to the {d} without keeping it",
    ),
    (
        "tap the {x}",
        "touch the {x} lightly",
        "make contact with the {x}",
        "give the {x} a gentle tap",
        "reach down and touch the {x}",
        "brush the {x} with your fingers",
        "put a fingertip on the {x}",
        "press gently on the {x}",
        "just feel the {x}",
        "lower your fingers onto the {x}",
        "touch the {x} without picking it up",
        "don't lift the {x}. Just tap it",
    ),
    (
        "tap the {y} then lift the {x}",
        "touch the {y} before picking up the {x}",
        "make contact with the {y} and then raise the {x}",
        "lift the {x} after tapping the {y}",
        "first touch the {y}, then hold the {x} up",
        "press the {y} and next hoist the {x}",
        "brush the {y} before you grasp and lift the {x}",
        "pick the {x} up once you've touched the {y}",
        "tap the {y} followed by a lift of the {x}",
        "give the {y} a tap and get the {x} airborne",
        "don't lift the {x} until you tap the {y}",
        "touch but don't grip the {y}, then lift the {x}",
    ),
)
TEST = (
    (
        "Can you get the {x} off the table for me?",
        "The {x} should stay suspended.",
        "I want the {x} held aloft, please.",
        "No tray this time. Just raise the {x}.",
    ),
    (
        "The {d} is where I want the {x} to end up.",
        "Could the {x} go into the {d} for me?",
        "I'd like to find the {x} resting in the {d}.",
        "Don't leave the {x} in the air. It belongs in the {d}.",
    ),
    (
        "Rest your fingertips on the {x}.",
        "All I need is a little tap on the {x}.",
        "Would you bring a finger into contact with the {x}?",
        "Leave the {x} on the table when you touch it.",
    ),
    (
        "Could you get the {x} off the table after a tap on the {y}?",
        "The {y} needs a touch first. Then raise the {x}.",
        "Before the {x} goes up, please touch the {y}.",
        "No grabbing the {y}. Touch it first and then pick up the {x}.",
    ),
)
WRAPS = (
    "{}.",
    "please {}.",
    "could you {}?",
    "I'd like you to {}.",
    "when you're ready, {} for me.",
)
NEGATIVE = ("{}.", "please {}.", "for this round, {}.", "whatever you do, {}.", "this time, {}.")
CONTEXT = ("", "One more job. ", "Over here, please. ", "For the next step, I need your help. ")
NOUN = (
    ("sponge", "foam", "cleaning sponge", "foam pad", "scrubber"),
    ("brick", "block", "blue brick", "building block", "cuboid"),
)
BIN = ("tray", "bin", "basket", "container", "receptacle")
ADJ = (
    ("left", "left-hand", "left", "left-hand", "leftmost"),
    ("right", "right-hand", "right", "right-hand", "rightmost"),
    ("red", "scarlet", "crimson", "red", "ruby"),
    ("blue", "azure", "blue", "azure", "cobalt"),
)
SLICES = ("canonical", "alias", "alternate", "novel")


def training_order():
    # Two simple starts, then a nested random sample spanning the grammar.
    order = np.random.default_rng(321).permutation([j for j in range(SIZES[-1]) if j not in (0, 4)])
    return (0, 4, *order)


def expand(i: int, held: bool) -> list[str]:
    verb, item, dest, chain = LABELS[i].tolist()
    kind = 3 if chain else verb
    rows = []
    for outer, f, noun in product(
        range(len(CONTEXT if held else WRAPS)),
        range(len(TEST[kind] if held else TRAIN[kind])),
        (0, 1, 2, 4) if held else range(4),
    ):
        # Cross the noun, container and direction vocabularies during training.
        adj = noun if held else (noun + f) % 4
        box = noun if held else (noun + outer + f // 4) % 4
        if held:
            form = CONTEXT[outer] + TEST[kind][f]
        else:
            instruction = TRAIN[kind][f]
            wrapper = NEGATIVE if instruction.startswith("don't") else WRAPS
            form = wrapper[outer].format(instruction)
        s = form.format(
            x=NOUN[item][noun], y=NOUN[1 - item][noun], d=f"{ADJ[dest - 1][adj]} {BIN[box]}"
        )
        rows.append(s[0].upper() + s[1:])
    if not held:
        rows = [rows[j] for j in training_order()]
    return rows


def prompts() -> np.ndarray:
    rows = np.array([expand(i, False) + expand(i, True) for i in range(len(NAMES))])
    if len(set(map(str.casefold, rows.flat))) != rows.size:
        raise ValueError("Duplicate phrase or split leakage")
    return rows


def features() -> torch.Tensor:
    with np.load(CACHE / "features.npz") as data:
        if data["revision"] != BGE_REVISION or not np.array_equal(data["text"], prompts()):
            raise ValueError("Rebuild the follow-up feature bank")
        return torch.from_numpy(data["bge"])


def build(local: bool):
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = prompts()
    with (OUT / "sentences.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["intent", "split", "index", "text"])
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                split = "train" if j < SIZES[-1] else SLICES[j % 4]
                writer.writerow([NAMES[i], split, j, text])
    torch.set_num_threads(3)
    vectors, _ = encode(rows, ROOT / "bge" if local else BGE, BGE_REVISION, True)
    np.savez(CACHE / "features.npz", revision=BGE_REVISION, text=rows, bge=vectors)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    build(parser.parse_args().local)
