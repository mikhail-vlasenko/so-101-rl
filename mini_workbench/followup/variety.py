"""Text-only sensitivity to task wording at fixed budget.

Reuse the first 48 unwrapped forms per intent, replacing the four prefaces
with 48 further base requests crossed with four nouns. Also score both probes
on a fresh set of 12 frames per task. No motor policy is retrained here.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from mini_workbench.transfer.commands import OMISSIONS, ROOT
from mini_workbench.transfer.phrases import BGE, BGE_REVISION, encode
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, write

from . import bank, probe

FRAMES = Path(__file__).with_name("frames.txt")


def sentences():
    # One block per task family, with the 12 evaluation frames at the end.
    blocks = [s.splitlines() for s in FRAMES.read_text().strip().split("\n\n")]
    rows = []
    for v, item, dest, chain in bank.LABELS.tolist():
        frames = blocks[3 if chain else v]
        if len(frames) != 60:
            raise ValueError(f"Expected 48 training and 12 evaluation frames, found {len(frames)}")
        texts = []
        for f, form in enumerate(frames):
            test = f >= 48
            for noun in (0, 1, 2, 4) if test else range(4):
                adj = noun if test else (noun + f) % 4
                box = noun if test else (noun + f // 12 + (f % 12) // 4 + 1) % 4
                texts.append(
                    form.format(
                        x=bank.NOUN[item][noun],
                        y=bank.NOUN[1 - item][noun],
                        d=f"{bank.ADJ[dest - 1][adj]} {bank.BIN[box]}",
                    )
                )
        rows.append(texts)
    rows = np.array(rows)
    main = bank.prompts()
    if len(set(map(str.casefold, (*rows.flat, *main.flat)))) != rows.size + main.size:
        raise ValueError("Repeated prompt across the two banks")
    return rows


def run(local):
    torch.set_num_threads(2)
    original = bank.features()
    phrases = sentences()
    vectors, _ = encode(phrases, ROOT / "bge" if local else BGE, BGE_REVISION, True)
    x = torch.from_numpy(vectors)
    size = bank.SIZES[-1]
    # Recover the unwrapped 12 frames from the same fixed training permutation.
    order = bank.training_order()
    keep = [i for i, j in enumerate(order) if j < 48]
    varied = torch.cat((original[:, keep], x[:, :192]), dim=1)
    assert varied.size(1) == size
    results = []
    torch.set_num_threads(1)
    for kind, seed, omit in product(("raw", "linear", "mlp"), INTEGRATION_SEEDS, OMISSIONS):
        old = probe.load(kind, seed, omit, size)
        new = probe.train(kind, seed, omit, size, varied)
        for label, reader in (("wrapped", old), ("varied", new)):
            for test, features in (("original", original[:, size:]), ("fresh", x[:, 192:])):
                with torch.inference_mode():
                    correct = reader.predict(features) == bank.LABELS[:, None]
                for i, ok in enumerate(correct):
                    results.append(
                        {
                            "kind": kind,
                            "seed": seed,
                            "omit": bank.NAMES[omit],
                            "training": label,
                            "test": test,
                            "intent": bank.NAMES[i],
                            "n": len(ok),
                            "exact": int(ok.all(-1).sum()),
                            "verb": int(ok[:, 0].sum()),
                            "item": int(ok[:, 1].sum()),
                            "destination": int(ok[:, 2].sum()),
                            "prefix": int(ok[:, 3].sum()),
                            "novel": int(ok[3::4].all(-1).sum()),
                            "first_frame": int(ok[0].all()),
                        }
                    )
    write(bank.OUT / "variety.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    run(parser.parse_args().local)
