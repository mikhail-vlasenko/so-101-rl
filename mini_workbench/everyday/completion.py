"""Causal stop probes for the clean 128-unit, eight-map actor.

Use only the frozen actor's activations, its goal and its actual inputs.
Fit and select on separate supported requests, then score first stops on
all tasks. Labels come from the independent judge after the forward pass.
No policy actions, requests or camera frames are perturbed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.completion import audit
from mini_workbench.dataset.motor import actor
from mini_workbench.followup.evaluate import Case
from mini_workbench.transfer.desk import HORIZON
from mini_workbench.transfer.pixels import GRID
from mini_workbench.transfer.runs import write

from . import capacity, confirm, fit, score
from .task import TASKS
from .text import PLAIN, TOTAL, TRAIN

FIT_BANKS = (141533, 174799, 219169)
VALIDATION = (286973, 341333)
TEST = (944879, 971009)
OUT = capacity.RESULTS / "completion"
STEPS = 600


def evidence(out, proprio, text):
    """One decision frame. Soft predicted masks only, never the target masks."""
    logits = out.masks[:, 0]
    grid = logits.unflatten(1, (GRID, GRID)).softmax(-1)[..., 1:]
    visual = grid.reshape(len(grid), GRID // 2, 2, GRID // 2, 2, 3).mean((2, 4)).flatten(1)
    return torch.cat(
        (out.hidden, proprio[:, 0], out.geometry[:, 0], out.done / 6, text, visual), dim=1
    )


class Monitor:
    def __init__(self, policy):
        self.policy = policy
        self.frames = []

    def __call__(self, obs, proprio, text, hidden):
        out = self.policy(obs, proprio, text, hidden)
        if len(self.frames) <= HORIZON:
            self.frames.append(evidence(out, proprio, text))
        return out


class Batch(NamedTuple):
    x: torch.Tensor
    prob: np.ndarray
    truth: np.ndarray
    ids: np.ndarray
    text: torch.Tensor


def collect(job, policy, codes, banks, ids, start, count):
    features, prob, truth, requests, goals = [], [], [], [], []
    for bank in banks:
        monitor = Monitor(policy)
        b = score.started(bank, [Case(i) for i in ids], job.omit, start, count).run(monitor, codes)
        features.append(torch.stack(monitor.frames, 1))
        prob.append(b.prob)
        truth.append(b.truth)
        requests.append(b.env.requests)
        goals.append(codes[b.actor_ids, b.forms])
    return Batch(
        torch.cat(features),
        np.concatenate(prob),
        np.concatenate(truth),
        np.concatenate(requests),
        torch.cat(goals),
    )


class StopHead(nn.Module):
    def __init__(self, width, recurrent):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(width, 64), nn.SiLU())
        self.memory = nn.GRU(64, 64, batch_first=True) if recurrent else None
        self.output = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, x, state=None):
        y = self.input(x)
        if self.memory is not None:
            y, state = self.memory(y, state)
        return self.output(y).squeeze(-1), state


def first_utility(logits, valid):
    """Reward a correct first stop, penalize a false one twelvefold.

    A differentiable hazard centered at 90% approximates one decision.
    The product of earlier survival probabilities prevents later correct
    readings from canceling an earlier mistake. Silence earns zero.
    """
    hazard = torch.sigmoid(2 * (logits - np.log(9)))
    survival = F.pad((1 - hazard[:, :-1]).cumprod(1), (1, 0), value=1)
    return (survival * hazard * (13 * valid - 12)).sum(1).mean()


def learn(batch, seed, recurrent, *, utility=False):
    torch.manual_seed(seed)
    model = StopHead(batch.x.shape[-1], recurrent)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    truth = torch.from_numpy(batch.truth).float()
    for step in range(STEPS):
        if step == 3 * STEPS // 4:
            opt.param_groups[0]["lr"] = 0.0008
        ix = torch.randint(len(batch.x), (48,), generator=rng)
        logits, _ = model(batch.x[ix])
        loss = F.binary_cross_entropy_with_logits(logits, truth[ix])
        if utility and step >= STEPS // 2:
            loss = loss - 0.35 * first_utility(logits, truth[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.inference_mode()
def signals(batch, models):
    result = {"actor": batch.prob}
    for name, model in models.items():
        result[name] = torch.cat([model(x)[0].sigmoid() for x in batch.x.split(128)]).numpy()
    result["both"] = np.minimum(result["mlp"], result["gru"])
    result["guard"] = np.minimum(result["actor"], result["both"])
    return result


def frozen(job):
    torch.set_num_threads(1)
    saved = torch.load(capacity.path(job, capacity.WIDE, job.rounds), weights_only=True)
    policy = actor(job.seed, TRAIN, capacity.WIDE)
    policy.load_state_dict(saved["actor"])
    policy.eval()
    x, extra = fit.features(job.backbone)
    net = fit.Reader(x.shape[-1])
    net.load_state_dict(saved["reader"])
    with torch.no_grad():
        z = net(x)
        codes = z[: len(TASKS) * TOTAL].reshape(len(TASKS), TOTAL, -1)
    return policy, codes, z[len(TASKS) * TOTAL :], extra


def assess(job):
    policy, codes, _, _ = frozen(job)
    examples = collect(job, policy, codes, FIT_BANKS, job.training, 0, TRAIN)
    models = {"mlp": learn(examples, job.seed, False), "gru": learn(examples, job.seed, True)}
    del examples
    dev = collect(
        job, policy, codes, VALIDATION, job.training, TRAIN + PLAIN, TOTAL - TRAIN - PLAIN
    )
    rules = {k: audit.select(p, dev.truth) for k, p in signals(dev, models).items()}
    del dev
    torch.save(
        {
            "models": {k: m.state_dict() for k, m in models.items()},
            "rules": {k: {b: tuple(r) for b, r in v.items()} for k, v in rules.items()},
        },
        capacity.ROOT / f"stop-{job.seed}-{job.omit}.pt",
    )
    rows = []
    for split, banks in (("matched", confirm.BANKS), ("fresh", TEST)):
        test = collect(job, policy, codes, banks, TASKS, TRAIN, PLAIN)
        rows.extend(results(job, split, test, signals(test, models), rules))
        del test
    return rows


def results(job, split, test, probabilities, rules):
    rows = []
    for name, p in probabilities.items():
        for budget, rule in rules[name].items():
            ticks = audit.crossings(p, rule)
            outcomes = audit.decisions(ticks, test.truth)
            for task in np.unique(test.ids):
                ix = test.ids == task
                rows.append(
                    dict(
                        seed=job.seed,
                        omit=job.omit,
                        split=split,
                        head=name,
                        budget=budget,
                        threshold=rule.threshold,
                        streak=rule.consecutive,
                        **score.info(job, task),
                        n=int(ix.sum()),
                        **audit.counts(outcomes, ix),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        write(OUT / "stops.csv", [r for group in pool.map(assess, capacity.folds()) for r in group])
