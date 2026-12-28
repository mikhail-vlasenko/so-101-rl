"""Decode ordered object roles on disjoint pairs. This is a language-only diagnostic."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mini_workbench.language_goals import COLORS, SHAPES

from .commands import FINAL, ROOT, TRAIN_FORMS
from .phrases import EXTRA, FORMS, HELD, LABELS, RESERVE, frozen, sentences, words
from .runs import CONFIRM_SEEDS, DEV_SEEDS, write

SIZES = (len(COLORS), len(SHAPES)) * 2 + (2,)
METHODS = ("id", "bag", "word_gru", "minilm", "paired", "contrast", "tokens", "bge", "bits")


def features(kind: str, extended: bool) -> Tensor:
    prompts = sentences(extended)
    if kind == "bits":
        labels = torch.tensor(LABELS)
        bits = torch.cat([F.one_hot(y, k) for y, k in zip(labels.T, SIZES, strict=True)], 1)
        return bits.float()[:, None].expand(-1, prompts.shape[1], -1)
    if kind == "id":
        return torch.arange(prompts.size).reshape(prompts.shape)
    if kind in ("bag", "word_gru"):
        return torch.tensor(words(prompts))
    encoder = "minilm" if kind in ("paired", "contrast") else kind
    return torch.from_numpy(frozen("extended" if extended else "role", encoder))


class Decoder(nn.Module):
    def __init__(self, kind: str, x: Tensor, sizes: tuple[int, ...]):
        super().__init__()
        self.kind = kind
        self.sizes = sizes
        dim = x.shape[-1]
        if kind in ("id", "bag", "word_gru"):
            self.lookup = nn.Embedding(
                int(x.max()) + 1, 64, padding_idx=None if kind == "id" else 0
            )
            dim = 64
        if kind == "word_gru":
            self.rnn = nn.GRU(dim, dim, batch_first=True)
        if kind == "tokens":
            self.attn = nn.Linear(dim, 4)
            self.value = nn.Linear(dim, 24)
            dim = 96
        self.net = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 96)
        )
        self.head = nn.Linear(96, sum(sizes))

    def forward(self, x: Tensor) -> tuple[tuple[Tensor, ...], Tensor]:
        if self.kind == "id":
            x = self.lookup(x)
        elif self.kind == "bag":
            x = self.lookup(x).sum(1)
        elif self.kind == "word_gru":
            sequence, _ = self.rnn(self.lookup(x))
            x = sequence[torch.arange(len(x)), (x != 0).sum(1) - 1]
        elif self.kind == "tokens":
            scores = self.attn(x).masked_fill(x.abs().sum(-1, keepdim=True) == 0, -torch.inf)
            x = (scores.softmax(1).transpose(1, 2) @ self.value(x)).flatten(1)
        z = self.net(x)
        return self.head(z).split(self.sizes, 1), z


def run(job: tuple[str, int, bool]) -> list[dict]:
    torch.set_num_threads(1)
    kind, seed, diverse = job
    extended = seed in CONFIRM_SEEDS
    torch.manual_seed(seed)
    x = features(kind, extended)
    y = torch.tensor(LABELS)
    pool = torch.from_numpy(np.where(~HELD)[0])
    training = list(range(TRAIN_FORMS))
    if diverse:
        training.extend(range(len(FORMS) + 1, len(FORMS) + 1 + len(EXTRA)))
    index = torch.tensor(training)
    model = Decoder(kind, x, SIZES)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(800):
        ids = pool[torch.randperm(len(pool))[:80]]
        forms = torch.randint(len(index), (len(ids),))
        a = x[ids, index[forms]]
        # Match both supervised views and both dropout draws. Only the
        # embedding penalty distinguishes the two pooled MiniLM fits.
        if kind in ("paired", "contrast"):
            b = x[ids, index[(forms + torch.randint(1, len(index), (len(ids),))) % len(index)]]
            a = torch.cat((a, b))
            ids = ids.repeat(2)
        logits, z = model(a)
        loss = sum(F.cross_entropy(v, t) for v, t in zip(logits, y[ids].T, strict=True))
        if kind == "contrast":
            first, second = F.normalize(z, dim=1).chunk(2)
            loss += 0.3 * F.cross_entropy(first @ second.T / 0.09, torch.arange(len(first)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    results = []
    novel = range(x.shape[1] - len(RESERVE), x.shape[1]) if extended else FINAL
    with torch.inference_mode():
        for case, mask, forms in (
            ("seen", ~HELD, range(TRAIN_FORMS)),
            ("pair", HELD, range(TRAIN_FORMS)),
            ("syntax", ~HELD, novel),
            ("both", HELD, novel),
            ("alias", ~HELD, (len(FORMS),)),
        ):
            ids = np.flatnonzero(mask)
            sample = x[ids][:, list(forms)].flatten(0, 1)
            logits, _ = model(sample)
            pred = torch.stack([l.argmax(1) for l in logits], 1).view(len(ids), len(forms), -1)
            match = pred == y[ids, None]
            exact = match.all(-1)
            both = exact.unflatten(0, (-1, 2)).all(1)
            results.append(
                {
                    "method": kind,
                    "seed": seed,
                    "diverse": diverse,
                    "case": case,
                    "n": exact.numel(),
                    "correct": int(exact.sum()),
                    "both_orders": int(both.sum()),
                    "mover": int(match[:, :, :2].all(-1).sum()),
                    "reference": int(match[:, :, 2:4].all(-1).sum()),
                    "direction": int(match[:, :, -1].sum()),
                }
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            *product(METHODS, DEV_SEEDS, (False,)),
            *product(
                ("word_gru", "tokens", "minilm", "bge", "paired", "contrast"),
                CONFIRM_SEEDS,
                (False, True),
            ),
        ]
        results = [r for rows in pool.map(run, jobs) for r in rows]
        write(ROOT / "roles.csv", results)
