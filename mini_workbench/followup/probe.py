"""Train with text alone, discarding the attribute decoder at the motor boundary.

Use a learned direction in 24 dimensions. Match cosine similarities within
a minibatch to overlap in annotations. Exact paraphrases have target 1.
A raw BGE linear decoder is diagnostic only, never used by the raw actor.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mini_workbench.transfer.commands import HOLD, OMISSIONS, PLACE, TOUCH
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, write

from .bank import CACHE, LABELS, NAMES, OUT, SIZES, SLICES, features

DIM = 24
WIDTHS = (3, 2, 5, 2)


class Encoder(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.register_buffer("center", torch.zeros(384))
        if kind == "raw":
            self.project = nn.Identity()
        elif kind == "linear":
            self.project = nn.Linear(384, DIM)
        elif kind == "mlp":
            self.project = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, DIM))
        else:
            raise ValueError(kind)

    def forward(self, x: Tensor):
        return F.normalize(self.project((x - self.center) * 32), dim=-1)


class Probe(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.encoder = Encoder(kind)
        self.read = nn.Linear(384 if kind == "raw" else DIM, sum(WIDTHS))

    def decode(self, z: Tensor):
        return self.read(z * 5).split(WIDTHS, -1)

    def predict(self, x: Tensor):
        return torch.stack([p.argmax(-1) for p in self.decode(self.encoder(x))], -1)


def train(kind: str, seed: int, omit: int, size: int, x: Tensor):
    torch.manual_seed(seed)
    model = Probe(kind)
    tasks = torch.arange(len(NAMES))
    tasks = tasks[tasks != omit]
    train_x = x[tasks, :size]
    model.encoder.center.copy_(train_x.mean((0, 1)))
    labels = LABELS[tasks]
    # Similarity supervision uses no directions assigned to individual fields.
    same = labels[:, None] == labels[None]
    similarity = same.float().mean(-1) * 2 - 1
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for _ in range(320):
        i = torch.randint(len(tasks), (128,), generator=rng)
        j = torch.randint(size, (128,), generator=rng)
        z = model.encoder(train_x[i, j])
        loss = sum(F.cross_entropy(logit, y) for logit, y in zip(model.decode(z), labels[i].T))
        if kind != "raw":
            loss = loss + 5 * F.mse_loss(z @ z.T, similarity[i[:, None], i[None]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def probe_path(kind, seed, omit, size):
    return CACHE / f"probe-{kind}-{seed}-{omit}-{size}.pt"


def load(kind, seed, omit, size):
    model = Probe(kind)
    model.load_state_dict(torch.load(probe_path(kind, seed, omit, size), weights_only=True))
    return model.eval()


def fit(job):
    torch.set_num_threads(1)
    kind, seed, omit, size = job
    x = features()
    model = train(kind, seed, omit, size, x)
    torch.save(model.state_dict(), probe_path(*job))
    return metrics(job, model, x)


@torch.inference_mode()
def metrics(job, model, x):
    kind, seed, omit, size = job
    prediction = model.predict(x[:, SIZES[-1] :])
    correct = prediction == LABELS[:, None]
    rows = []
    for i, name in enumerate(NAMES):
        for s, category in enumerate(SLICES):
            ok = correct[i, s :: len(SLICES)]
            verbs = prediction[i, s :: len(SLICES), 0]
            rows.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "omit": NAMES[omit],
                    "train": size * (len(NAMES) - 1),
                    "intent": name,
                    "lexicon": category,
                    "n": len(ok),
                    "exact": int(ok.all(-1).sum()),
                    "first_frame": int(ok[0].all()),
                    "contrast": int(ok[3::4].all(-1).sum()),
                    "as_hold": int((verbs == HOLD).sum()),
                    "as_place": int((verbs == PLACE).sum()),
                    "as_touch": int((verbs == TOUCH).sum()),
                    "verb": int(ok[:, 0].sum()),
                    "item": int(ok[:, 1].sum()),
                    "destination": int(ok[:, 2].sum()),
                    "prefix": int(ok[:, 3].sum()),
                }
            )
    return rows


if __name__ == "__main__":
    jobs = product(("raw", "linear", "mlp"), INTEGRATION_SEEDS, OMISSIONS, SIZES)
    with ProcessPoolExecutor(7) as pool:
        write(OUT / "probes.csv", [row for group in pool.map(fit, jobs) for row in group])
