"""Finite instruction grammar and offline MiniLM cache for the desk study.

Run once with the optional transformers dependency. Training reads only NumPy
arrays. Goal indices are for sampling, world construction and scoring only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TEXT_DIM = 384
CACHE = Path("outputs/language/minilm.npz")

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("cube", "ball", "sponge")
MARKS = ("star", "heart", "moon")

# First four phrasings train, last two test novel wording. For two-step
# commands, even indices name the outcome, odd indices spell out both steps.
TEMPLATES = {
    "touch": (
        "Touch the {item}.",
        "Tap the {item}.",
        "Reach for the {item}.",
        "Please touch the {item} with open fingers.",
        "Give the {item} a tap.",
        "Make contact with the {item} without taking it.",
    ),
    "pick": (
        "Pick up the {item}.",
        "Grasp the {item}.",
        "Grab the {item}.",
        "Please lift the {item} off the desk.",
        "Take hold of the {item}.",
        "The {item} is the one to seize.",
    ),
    "open": (
        "Open the case.",
        "Press the latch.",
        "Pop the lid open.",
        "Please open the clear box.",
        "Raise the cover.",
        "Unfasten the container.",
    ),
    "drop": (
        "Release what you hold in the {mark} tray.",
        "Drop it on the {mark}.",
        "Set it down in the tray with the {mark}.",
        "Put it on the {mark} symbol.",
        "Let go over the {mark}.",
        "The tray marked with a {mark} is where it belongs.",
    ),
    "place": (
        "Put the {item} in the {mark} tray.",
        "Pick up the {item} and drop it on the {mark}.",
        "Move the {item} to the tray with the {mark}.",
        "Grasp the {item} then release it in the {mark} tray.",
        "The {mark} tray needs the {item}.",
        "Take the {item} and leave it by the {mark} symbol.",
    ),
    "retrieve": (
        "Get the {item} out of the case.",
        "Open the case and pick up the {item}.",
        "Retrieve the {item} from under the lid.",
        "Press the latch then grasp the {item}.",
        "Fetch the {item} from the container.",
        "Lift the cover and take hold of the {item}.",
    ),
    "access": (
        "Touch the {item} inside the case.",
        "Open the case and touch the {item}.",
        "Tap the {item} under the lid.",
        "Press the latch then tap the {item}.",
        "Make contact with the {item} in the container.",
        "Lift the cover and give the {item} a tap.",
    ),
}
ATOMIC = ("touch", "pick", "open", "drop")
COVERED = ("retrieve", "access")
SEEN = range(4)
NOVEL = range(4, 6)
ALIAS = 6
ALIASES = ("scarlet", "azure", "emerald", "golden")


@dataclass(frozen=True)
class Goal:
    verb: str
    color: int = -1
    shape: int = -1
    mark: int = -1

    def prompt(self, variant: int) -> str:
        colors = COLORS
        if variant == ALIAS:
            colors = ALIASES
            variant = 0
        item = f"{colors[self.color]} {SHAPES[self.shape]}" if self.color >= 0 else ""
        mark = MARKS[self.mark] if self.mark >= 0 else ""
        return TEMPLATES[self.verb][variant].format(item=item, mark=mark)

    @property
    def split(self) -> str:
        if self.verb == "place" and self.mark == (self.color + self.shape) % len(MARKS):
            return "L2"
        if self.verb == "access" or (self.verb == "retrieve" and (self.color + self.shape) % 2):
            return "L3"
        return "train"


ITEMS = tuple(product(range(len(COLORS)), range(len(SHAPES))))
GOALS = (
    (Goal("open"),)
    + tuple(Goal("drop", mark=m) for m in range(len(MARKS)))
    + tuple(Goal(v, c, s) for v in ("touch", "pick", *COVERED) for c, s in ITEMS)
    + tuple(Goal("place", c, s, m) for c, s in ITEMS for m in range(len(MARKS)))
)
PROMPTS = np.array([[g.prompt(i) for i in (*SEEN, *NOVEL, ALIAS)] for g in GOALS])


def load_cache(path: Path = CACHE) -> np.ndarray:
    with np.load(path) as data:
        vectors = data["vectors"]
        if (
            data["revision"] != REVISION
            or not np.array_equal(data["prompts"], PROMPTS)
            or vectors.shape != (*PROMPTS.shape, TEXT_DIM)
            or not np.allclose(np.linalg.norm(vectors, axis=-1), 1)
        ):
            raise ValueError(f"Stale or invalid embeddings in {path}. Rebuild the MiniLM cache.")
        return vectors


def encode(local: Path | None) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    source = local or MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = AutoModel.from_pretrained(source, revision=REVISION).eval()
    batches = []
    with torch.inference_mode():
        for batch in np.array_split(PROMPTS.flatten(), 16):
            tokens = tokenizer(batch.tolist(), padding=True, return_tensors="pt")
            states = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (states * mask).sum(1) / mask.sum(1)
            batches.append(torch.nn.functional.normalize(pooled))
    vectors = torch.cat(batches).numpy().reshape(*PROMPTS.shape, -1)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, prompts=PROMPTS, vectors=vectors, revision=REVISION)
    print(CACHE, load_cache().shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Local snapshot of the pinned MiniLM revision")
    encode(parser.parse_args().local)
