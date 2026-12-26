"""Offline frozen features for arm commands and a separate role-binding probe.

Role task: identify which item to move and the reference item, even when a
swap preserves the bag of words. No physics or control is scored here.
"""

from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from mini_workbench.language_goals import (
    ALIASES,
    COLORS,
    ITEMS,
    MODEL,
    REVISION,
    SHAPES,
)

from .commands import PROMPTS, ROOT

BGE = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

# Left and right are relative to the reference. Include both noun orders.
FORMS = (
    "Place the {a} to the {d} of the {b}.",
    "Move the {a} just {d} of the {b}.",
    "Set the {a} on the {d} side of the {b}.",
    "To the {d} of the {b}, put the {a}.",
    "Keep the {b} still and put the {a} to its {d}.",
    "The {a} belongs on the {d} of the {b}.",
    "The {b} is the landmark. Leave the {a} just to its {d}.",
    "Could you shift the {a} so it sits immediately {d} of the {b}?",
)
# Additional surface forms for the follow-up, after the initial syntax probe.
EXTRA = (
    "The {b} should stay put. Take the {a} over to its {d}.",
    "I need the {a} on the {d} of the {b}.",
    "Without disturbing the {b}, move the {a} to its {d}.",
    "Would you slide the {a} {d} of the {b}?",
    "Use the {b} as your guide and position the {a} to its {d}.",
    "Put the {a} next to the {b} on its {d} side.",
    "There is a {b}. On its {d}, set down the {a}.",
    "Pick up the {a}, go to the {b} and drop it on the {d}.",
)
RESERVE = (
    "Using the {b} as a reference, can you place the {a} on its {d}?",
    "The {a} needs to be immediately {d} of the {b}, please.",
    "Leave the {b} alone. Set the {a} down just to its {d}.",
    "I'd like you to relocate the {a} to the {d} of the {b}.",
)

# Both orders of every withheld unordered pair are absent from training.
PAIRS = tuple(
    (a, b, d)
    for i, j in combinations(range(len(ITEMS)), 2)
    for d in range(2)
    for a, b in ((i, j), (j, i))
)
LABELS = np.array([(*ITEMS[a], *ITEMS[b], d) for a, b, d in PAIRS])
HELD = np.array([(a + b) % 4 == 1 for a, b, _ in PAIRS])


def name(i: int, alias: bool) -> str:
    color, shape = ITEMS[i]
    return f"{(ALIASES if alias else COLORS)[color]} {SHAPES[shape]}"


def sentences(extended: bool = False) -> np.ndarray:
    forms = (*FORMS, FORMS[0])
    if extended:
        forms += EXTRA + RESERVE
    return np.array(
        [
            [
                form.format(
                    a=name(a, k == len(FORMS)), b=name(b, k == len(FORMS)), d=("left", "right")[d]
                )
                for k, form in enumerate(forms)
            ]
            for a, b, d in PAIRS
        ]
    )


def words(prompts: np.ndarray) -> np.ndarray:
    ids: dict[str, int] = {}
    rows = []
    for s in prompts.flat:
        tokens = re.findall("[a-z]+", s.lower())
        rows.append([ids.setdefault(t, len(ids) + 1) for t in tokens])
    width = max(map(len, rows))
    return np.array([r + [0] * (width - len(r)) for r in rows]).reshape(*prompts.shape, width)


def encode(prompts: np.ndarray, source: str | Path, revision: str, cls: bool):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModel.from_pretrained(source, revision=revision).eval()
    encoded = tokenizer(prompts.flatten().tolist(), padding=True, return_tensors="pt")
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(encoded.input_ids), 64):
            ids = encoded.input_ids[start : start + 64]
            mask = encoded.attention_mask[start : start + 64]
            states = model(input_ids=ids, attention_mask=mask).last_hidden_state
            outputs.append(states * mask.unsqueeze(-1))
    all_tokens = torch.cat(outputs)
    pooled = (
        all_tokens[:, 0] if cls else all_tokens.sum(1) / encoded.attention_mask.sum(1, keepdim=True)
    )
    sentence = torch.nn.functional.normalize(pooled).numpy().reshape(*prompts.shape, -1)
    tokens = (
        torch.nn.functional.normalize(all_tokens, dim=-1)
        .numpy()
        .reshape(*prompts.shape, *all_tokens.shape[1:])
    )
    return sentence, tokens


def cache(local: bool) -> None:
    import torch

    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, prompts in (
        ("command", PROMPTS),
        ("role", sentences()),
        ("extended", sentences(True)),
    ):
        sentence, tokens = encode(
            prompts, Path("outputs/minilm") if local else MODEL, REVISION, False
        )
        bge, _ = encode(prompts, ROOT / "bge" if local else BGE, BGE_REVISION, True)
        np.savez(
            ROOT / f"{key}.npz",
            prompts=prompts,
            minilm=sentence,
            bge=bge,
            tokens=tokens,
            revisions=[REVISION, BGE_REVISION],
        )
        print(key, tokens.shape, flush=True)


def frozen(key: str, kind: str) -> np.ndarray:
    prompts = PROMPTS if key == "command" else sentences(key == "extended")
    with np.load(ROOT / f"{key}.npz") as data:
        if not np.array_equal(data["prompts"], prompts) or not np.array_equal(
            data["revisions"], [REVISION, BGE_REVISION]
        ):
            raise ValueError("Rebuild the transfer text cache")
        return data[kind]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    cache(parser.parse_args().local)
