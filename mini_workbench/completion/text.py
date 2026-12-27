"""Extra training grammar and separate validation wording. Reuse the follow-up splits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from mini_workbench.followup import bank, probe, variety
from mini_workbench.transfer.commands import ROOT
from mini_workbench.transfer.phrases import BGE, BGE_REVISION, encode

OUT = Path("research/completion")
CACHE = Path("outputs/completion")
EXTRA = 192
VALIDATION = 48


def texts():
    original = bank.features()
    with np.load(CACHE / "extra.npz") as data:
        if data["revision"] != BGE_REVISION or not np.array_equal(
            data["text"], variety.sentences()
        ):
            raise ValueError("Rebuild the completion text cache")
        extra = torch.from_numpy(data["bge"])
    return original, extra


def independent_reader(job, original, extra):
    keep = [i for i, j in enumerate(bank.training_order()) if j < 48]
    varied = torch.cat((original[:, keep], extra[:, :EXTRA]), 1)
    return probe.train("mlp", job.seed, job.omit, bank.SIZES[-1], varied).encoder.requires_grad_(
        False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    torch.set_num_threads(3)
    phrases = variety.sentences()
    vectors, _ = encode(
        phrases, ROOT / "bge" if parser.parse_args().local else BGE, BGE_REVISION, True
    )
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE / "extra.npz", revision=BGE_REVISION, text=phrases, bge=vectors)
