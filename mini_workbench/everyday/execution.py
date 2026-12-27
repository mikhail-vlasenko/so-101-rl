"""Share movements while keeping the dense reader and wrist sensors fixed.

The wrist proxy is symmetric under horizontal reflection. Learn orientation from
supported training text and make the motor representation insensitive to
left vs right. Mirror measurements and actions consistently in that frame.
A second policy removes object identity only from the direct motor goal.
Its visual attention receives the full dense input. No reflection is needed.
The environment, intervention schedule and physical scorer are unchanged.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.followup import train
from mini_workbench.followup.policy import GRID, Policy
from mini_workbench.followup.probe import DIM
from mini_workbench.transfer.pixels import GRID as WIDTH
from mini_workbench.transfer.runs import write

from . import fit, score
from .task import CACHE, OUT, SIDE, Everyday, guide
from .text import TRAIN

RESULTS = OUT / "execution"
VARIANTS = {
    "frame": ("frame", "frame-smooth"),
    "motion": ("motion", "motion-smooth", "metric"),
    "combined": ("combined", "combined-smooth", "focus"),
}
METHODS = {variant: method for method, variants in VARIANTS.items() for variant in variants}
INVERSE_TEMPERATURE = 32


def jobs():
    return [j for j in fit.jobs() if j.scope == "extended"]


def reflection(images):
    b, t = images.shape[:2]
    pixels = images.view(b, t, WIDTH, WIDTH, 2, 2, 3)
    return pixels.flip((3, 5)).reshape_as(images)


class Sharing(Policy):
    def __init__(self, seed):
        super().__init__(replace(GRID["skip"], size=TRAIN), seed)
        self.encoder = nn.Identity()
        self.register_buffer("memory", torch.empty(0, DIM), persistent=False)
        self.register_buffer("keys", torch.empty(DIM, 0), persistent=False)
        self.compact = nn.Sequential(nn.Linear(DIM, 64), nn.Tanh(), nn.Linear(64, DIM))

    def invariant(self, z):
        code = F.normalize(self.compact(z), dim=-1)
        if len(self.memory):
            similarity = z @ self.keys if self.keys.numel() else code @ self.memory.T
            weights = (INVERSE_TEMPERATURE * similarity).softmax(-1)
            code = F.normalize(weights @ self.memory, dim=-1)
        return code

    def goal(self, text):
        return super().goal(self.invariant(text))

    def align(self, x, labels):
        labels = labels.repeat_interleave(TRAIN, dim=0)
        same = (labels[:, None] == labels).all(-1).float()
        opt = torch.optim.AdamW(self.compact.parameters(), lr=0.008)
        for _ in range(320):
            z = self.invariant(x)
            loss = ((z @ z.T - same).square() * (1 + 8 * same)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.compact.requires_grad_(False)


def affinity_keys(z, labels):
    """Learn continuous affinities to supported motor examples.

    Fit ridge regression from frozen directions to the fraction of shared
    movement attributes for every training pair. No labels enter a query.
    """
    labels = labels.repeat_interleave(TRAIN, dim=0)
    similarity = (labels[:, None] == labels).float().mean(-1)
    return torch.linalg.solve(z.T @ z + 0.1 * torch.eye(DIM), z.T @ similarity)


class Motion(Sharing):
    def calibrate(self, codes, ids):
        self.align(codes[list(ids)].reshape(-1, DIM), fit.LABELS[list(ids)][:, [0, 2]])

    def query_goal(self, text, z):
        return Policy.goal(self, text)


class Frame(Sharing):
    def __init__(self, seed):
        super().__init__(seed)
        self.register_buffer("axis", torch.zeros(DIM))

    def calibrate(self, codes, ids):
        x = codes[list(ids)].reshape(-1, DIM)
        signs = torch.tensor(SIDE[list(ids)]).repeat_interleave(TRAIN)
        y = (signs == 1).float() - (signs == 0).float()
        self.axis.copy_(torch.linalg.solve(x.T @ x + 0.03 * torch.eye(DIM), x.T @ y))
        self.align(x, self.groups(ids))

    def groups(self, ids):
        return fit.LABELS[list(ids), :2]

    def forward(self, obs, proprio, text, hidden):
        flip = text @ self.axis < -0.5
        rgb = torch.where(flip[:, None, None, None], reflection(obs), obs)
        p = proprio.clone()
        p[flip, :, 0::4] *= -1
        out = super().forward(rgb, p, text, hidden)
        action = out.action.clone()
        action[flip, :, 0] *= -1
        geometry = out.geometry.clone()
        geometry[flip, :, :4:2] *= -1
        # Auxiliary supervision stays in the original camera frame.
        masks = out.masks.unflatten(2, (WIDTH, WIDTH))
        masks = torch.where(flip[:, None, None, None, None], masks.flip(3), masks)
        return out._replace(action=action, geometry=geometry, masks=masks.flatten(2, 3))


class Combined(Frame):
    """Share the action across items and across reflected directions.

    The optional focus treatment retrieves training vectors for the visual
    queries. Direction is always read from the original dense vector.
    """

    def __init__(self, seed):
        super().__init__(seed)
        self.register_buffer("focus_keys", torch.empty(DIM, 0), persistent=False)
        self.register_buffer("focus_values", torch.empty(0, DIM), persistent=False)

    def groups(self, ids):
        return fit.LABELS[list(ids), :1]

    def query_goal(self, text, z):
        if self.focus_keys.numel():
            attention = (INVERSE_TEMPERATURE * (text @ self.focus_keys)).softmax(-1)
            text = F.normalize(attention @ self.focus_values, dim=-1)
        return Policy.goal(self, text)


def create(method, seed):
    return {"frame": Frame, "motion": Motion, "combined": Combined}[method](seed)


def weights(job, method):
    return CACHE.parent / method / job.path.name


def train_one(job, method):
    torch.set_num_threads(1)
    start = monotonic()
    _, reader, x, _ = fit.read_checkpoint(job)
    ids = job.training
    codes = fit.training_codes(job, reader, x)
    policy = create(method, job.seed)
    policy.calibrate(codes, ids)
    begin = monotonic()
    train.optimize(policy, codes, job.seed, job.omit, train.Suite(ids, Everyday, guide, job.rounds))
    torch.save(policy.state_dict(), weights(job, method))
    return dict(
        **score.key(job),
        method=method,
        calibration=round(begin - start, 3),
        motor=round(monotonic() - begin, 3),
    )


def load(job, variant):
    method = METHODS[variant]
    policy = create(method, job.seed)
    policy.load_state_dict(torch.load(weights(job, method), weights_only=True))
    _, reader, x, extra = fit.read_checkpoint(job)
    if method != variant:
        with torch.no_grad():
            train_x = fit.training_inputs(job, x)
            z = reader(train_x.flatten(0, 1))
            policy.memory = policy.invariant(z)
            labels = fit.LABELS[list(job.training)]
            if variant == "metric":
                policy.keys = affinity_keys(z, labels[:, [0, 2]])
            if variant == "focus":
                policy.focus_keys = affinity_keys(z, labels[:, :2])
                policy.focus_values = z
    return policy.eval(), reader, x, extra


def evaluate(job, variant):
    tables = score.score(job, loader=partial(load, variant=variant))
    del tables["language"]  # Reader predictions are identical to the extended run.
    for table in tables.values():
        for row in table:
            row["name"] = variant
    return tables


def run(pair):
    job, method = pair
    row = train_one(job, method)
    print(row, flush=True)
    results = [evaluate(job, v) for v in VARIANTS[method]]
    return row, results


def export(results):
    write(RESULTS / "runs.csv", [r for r, _ in results])
    score.export([group for _, groups in results for group in groups], RESULTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for method in VARIANTS:
        (CACHE.parent / method).mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        export(list(pool.map(run, [(j, m) for j in jobs() for m in VARIANTS])))
