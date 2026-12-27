"""An intentionally small bank with 14 direct, five conversational and
one contrastive training request per task. Hold out whole sentence frames.
The first eight test frames are the ordinary benchmark. The earlier
speaker bank supplies an independently authored check on shared tasks.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mini_workbench.dataset.data import dataset, normalize
from mini_workbench.dataset.embed import BACKBONES
from mini_workbench.transfer.phrases import encode
from mini_workbench.transfer.runs import write

from .task import ACTIONS, CACHE, CORE, INTENTS, NAMES, OUT

TRAIN = 20
PLAIN = 8
TOTAL = 32
WORDS = ("sponge", "brick")


def phrases():
    blocks = Path(__file__).with_name("phrases.txt").read_text().strip().split("\n\n")
    sets = {}
    for verb, block in zip(ACTIONS, blocks, strict=True):
        title, *rows = block.splitlines()
        if title != f"[{verb}]" or len(rows) != TOTAL + 1 or rows.pop(TRAIN) != "---":
            raise ValueError(f"Check {verb} phrase count")
        sets[verb] = rows
    table = []
    for verb, item, side in INTENTS:
        prompts = []
        for j, frame in enumerate(sets[verb]):
            names = WORDS if j % 5 != 3 else ("yellow sponge", "blue block")
            prompts.append(
                frame.format(x=names[item], y=names[1 - item], s=("left", "right")[side])
            )
        table.append(prompts)
    texts = np.array(table)
    if len(set(map(normalize, texts.flat))) != texts.size:
        raise ValueError("Repeated command")
    return texts


def ordinary(r):
    if r.task not in CORE or r.split != "test" or r.alias or set(r.flags) & set("nctvm"):
        return False
    tokens = normalize(r.text).split()
    words = set(tokens)
    _, item, side = INTENTS[r.task]
    noun = {"sponge"} if item == 0 else {"brick", "block"}
    target = side < 0 or (words & {"left", "right"} and words & {"tray", "bin", "basket"})
    return bool(4 <= len(tokens) <= 14 and words & noun and target)


def speakers(table):
    used = set(map(normalize, table.flat))
    return [r for r in dataset() if ordinary(r) and normalize(r.text) not in used]


def source():
    table = phrases()
    return table, speakers(table)


def build(local):
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    table, extra = source()
    texts = np.array([*table.flat, *(r.text for r in extra)])
    records = []
    for i, row in enumerate(table):
        for j, text in enumerate(row):
            split = (
                "train"
                if j < TRAIN
                else "ordinary"
                if j < TRAIN + PLAIN
                else "natural"
                if j < TOTAL - 1
                else "contrast"
            )
            records.append({"task": NAMES[i], "split": split, "author": "desk", "text": text})
    records.extend(
        {"task": NAMES[r.task], "split": "speaker", "author": r.author, "text": r.text}
        for r in extra
    )
    write(OUT / "requests.csv", records)
    torch.set_num_threads(5)
    for name in ("small", "base"):
        model, revision, path = BACKBONES[name]
        x = encode(texts, path if local else model, revision, True)[0]
        np.savez(
            CACHE / f"{name}.npz",
            texts=texts,
            vectors=x,
            extra=[r.task for r in extra],
            revision=revision,
        )
        print(name, x.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    build(parser.parse_args().local)
