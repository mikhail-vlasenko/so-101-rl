"""Frozen motion weights, new text readout. No test-time parsing rules.

A language-only classifier predicts verb, mover, and target probabilities.
The motor actor already accepts soft roles. Compare full captions with and
without extra underspecified examples, masking the unspecified role in the
loss. None of those examples contains a withheld object-destination pair.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from .actor import Recipe
from .audit import evaluate
from .checks import load
from .commands import (
    COMMANDS,
    DESTINATIONS,
    DEV,
    FINAL,
    ITEM,
    ITEMS,
    PLACE,
    PROMPTS,
    ROOT,
    TARGET,
    TEMPLATES,
    TRAIN_FORMS,
    VERB,
)
from .learn import train_ids
from .phrases import BGE, BGE_REVISION, MODEL, REVISION, encode, words
from .roles import Decoder
from .runs import CONFIRM_SEEDS, jobs, layout_seed, write

OTHER_TRAYS = (
    "marked",
    "striped",
    "square",
    "rear",
    "plastic",
    "metal",
    "round",
    "nearest",
    "large",
    "empty",
    "wooden",
    "middle",
)
OTHER_ITEMS = (
    "object",
    "ball",
    "marker",
    "block",
    "car",
    "bottle",
    "key",
    "brush",
    "eraser",
    "ring",
    "lid",
    "spoon",
)


def examples() -> tuple[np.ndarray, np.ndarray]:
    texts, labels = [], []
    for i, c in enumerate(COMMANDS):
        for sentence in PROMPTS[i]:
            texts.append(sentence)
            labels.append((c.verb, c.item, c.target))
    for tray, other in zip(OTHER_TRAYS, OTHER_ITEMS, strict=True):
        for i, item in enumerate(ITEMS):
            for template in TEMPLATES[PLACE][:TRAIN_FORMS]:
                texts.append(template.format(item=item, target=tray))
                labels.append((PLACE, i, -1))
        for d, target in enumerate(DESTINATIONS):
            for template in TEMPLATES[PLACE][:TRAIN_FORMS]:
                texts.append(template.format(item=other, target=target))
                labels.append((PLACE, -1, d))
    return np.array(texts), np.array(labels)


def cache(local: bool) -> None:
    from pathlib import Path

    torch.set_num_threads(2)
    sentences, _ = examples()
    sentence, tokens = encode(
        sentences, Path("outputs/minilm") if local else MODEL, REVISION, False
    )
    bge, _ = encode(sentences, ROOT / "bge" if local else BGE, BGE_REVISION, True)
    np.savez(
        ROOT / "parse.npz",
        prompts=sentences,
        minilm=sentence,
        tokens=tokens,
        bge=bge,
        revisions=[REVISION, BGE_REVISION],
    )


def train_reader(
    cfg: Recipe, seed: int, kind: str, partial: int, repeats: int, mask_verb: bool
) -> tuple[Decoder, torch.Tensor]:
    torch.manual_seed(seed)
    prompts, labels = examples()
    if kind in ("bag", "word_gru"):
        x = torch.from_numpy(words(prompts))
    else:
        with np.load(ROOT / "parse.npz") as data:
            if not np.array_equal(data["prompts"], prompts) or not np.array_equal(
                data["revisions"], [REVISION, BGE_REVISION]
            ):
                raise ValueError("Refresh the caption cache")
            x = torch.from_numpy(data[kind])
    command_ids = np.arange(PROMPTS.size).reshape(PROMPTS.shape)
    pool = command_ids[train_ids(cfg), :TRAIN_FORMS].flatten()
    if partial:
        stride = (len(ITEMS) + len(DESTINATIONS)) * TRAIN_FORMS
        extra = np.arange(PROMPTS.size, PROMPTS.size + partial * stride)
        keep = (labels[extra, 2] < 0) | ((labels[extra, 2] >= 2) == cfg.color)
        pool = np.concatenate((pool, np.tile(extra[keep], repeats)))
    y = torch.tensor(labels[pool])
    if mask_verb:
        y[pool >= PROMPTS.size, 0] = -1
    y[:, 2] = torch.where(y[:, 2] < 0, -1, y[:, 2] % 2)
    model = Decoder(kind, x, (3, 2, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(180):
        rows = torch.randperm(len(pool))[:64]
        logits, _ = model(x[pool[rows]])
        loss = sum(
            F.cross_entropy(z, t, ignore_index=-1)
            for z, t in zip(logits, y[rows].T, strict=True)
            if (t >= 0).any()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(), x[: PROMPTS.size]


@torch.inference_mode()
def decode(model: Decoder, x: torch.Tensor, color: bool) -> torch.Tensor:
    logits, _ = model(x)
    v, i, d = [a.softmax(1) for a in logits]
    pad = torch.zeros_like(d)
    return torch.cat([v, i, pad, d] if color else [v, i, d, pad], 1)


def fit(cfg: Recipe, seed: int, kind: str, partial: int, repeats: int = 1) -> torch.Tensor:
    model, x = train_reader(cfg, seed, kind, partial, repeats, False)
    return decode(model, x, cfg.color).reshape(*PROMPTS.shape, -1)


def run(job) -> list[dict]:
    path, cfg, seed = job
    torch.set_num_threads(1)
    actor = load(path, cfg)
    confirm = seed in CONFIRM_SEEDS
    forms = (0, *FINAL) if confirm else (0, DEV)
    rows = []
    if cfg.omit < 0:
        raise ValueError("The reader comparison requires a withheld command")
    ids = [cfg.omit]
    for kind in ("minilm", "tokens", "bge", "bag", "word_gru"):
        for partial in (0, 1, len(OTHER_ITEMS)):
            codes = fit(cfg, seed, kind, partial)
            for f in forms:
                code = codes[ids, f]
                verb = code[:, :3].argmax(1).numpy()
                item = code[:, 3:5].argmax(1).numpy()
                target = code[:, 5:].argmax(1).numpy()
                exact = (
                    (verb == VERB[ids])
                    & (item == ITEM[ids])
                    & ((TARGET[ids] < 0) | (target == TARGET[ids]))
                )
                # Exercise the motion policy only on the withheld goal.
                row = {
                    "parent": path.name,
                    "seed": seed,
                    "omit": cfg.omit,
                    "decoder": kind,
                    "partial": partial,
                    "form": f,
                    "commands": len(ids),
                    "parsed": int(exact.sum()),
                    "n": "",
                    "win": "",
                }
                env = evaluate(actor, layout_seed(seed), 64, form=f, codes=codes, only=cfg.omit)
                row.update(n=env.n, win=int(env.win.sum()))
                rows.append(row)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--local", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if args.cache:
        cache(args.local)
    else:
        blocks = ["confirm"] if args.confirm else ["grounded"]
        tasks = [
            j
            for block in blocks
            for j in jobs(block)
            if j[1].fusion == "roles" and j[1].language == "bits" and j[1].omit >= 0
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            rows = [r for result in workers.map(run, tasks) for r in result]
        write(ROOT / ("parse_confirm.csv" if args.confirm else "parse.csv"), rows)
