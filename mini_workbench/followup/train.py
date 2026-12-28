"""Matched corrective imitation runs. Fixed horizon, no policy stop action.

Use disjoint random streams for sampling trajectories and drawing minibatches.
The offline probe sees no desk transitions. Only the fine-tuning treatments
update its projection during imitation. We always train through success.
"""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from mini_workbench.transfer.camera import SCALE
from mini_workbench.transfer.commands import BITS, OMISSIONS
from mini_workbench.transfer.desk import HORIZON, layouts
from mini_workbench.transfer.learn import BATCH
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, ROUNDS, UPDATES, WORLDS
from mini_workbench.transfer.sensors import Sensor, motor
from mini_workbench.transfer.teacher import correction

from . import probe
from .bank import CACHE, FINAL, MOTOR_TASKS, features
from .policy import GRID, Policy
from .task import Trial


class Job(NamedTuple):
    name: str
    seed: int
    omit: int

    @property
    def run(self):
        return f"{self.name}-{self.seed}-{self.omit}"

    @property
    def path(self):
        return CACHE / f"{self.run}.pt"


def jobs():
    return [
        Job(name, seed, omit) for seed, omit, name in product(INTEGRATION_SEEDS, OMISSIONS, GRID)
    ]


def slots():
    return torch.from_numpy(BITS[FINAL, :7])


def load(job):
    saved = torch.load(job.path, weights_only=True)
    policy = Policy(GRID[job.name], job.seed)
    policy.load_state_dict(saved["actor"])
    return policy.eval(), saved["seconds"]


class Examples(NamedTuple):
    images: Tensor
    motors: Tensor
    text: Tensor
    action: Tensor
    geometry: Tensor
    masks: Tensor
    complete: Tensor
    valid: Tensor


def rehearse_handoff(env: Trial, previous: np.ndarray, seed: int):
    """Start a quarter of placement requests in a centered, already loaded grip.

    Keep the physical grasp consistent with object width, jaw travel and
    hand offset. The new task has no previous success or transport history.
    """
    rng = np.random.default_rng([seed, 67])
    rows = env.place & (rng.random(env.n) < 0.25)
    item = env.item[rows]
    n = int(rows.sum())
    env.offset[rows] = rng.uniform(-7, 7, (n, 2))
    env.hand[rows, :2] = env.subject[rows] - env.offset[rows]
    env.hand[rows, 2] = rng.uniform(90, 115, n)
    env.held[rows] = item
    env.jaw[rows] = env.stall[rows, item]
    env.height[rows, item] = env.hand[rows, 2]
    previous[rows, 3] = -1


class Suite(NamedTuple):
    tasks: tuple[int, ...]
    trial: type[Trial]
    teacher: Callable[[Trial], np.ndarray]
    rounds: int = ROUNDS
    rehearse_disturbances: bool = False


# Preserve the earlier follow-up and speaker studies' recovery protocol.
STANDARD = Suite(MOTOR_TASKS, Trial, correction, rehearse_disturbances=True)


@torch.no_grad()
def collect(
    policy: Policy,
    codes: Tensor,
    omit: int,
    seed: int,
    n: int,
    beta: float,
    suite: Suite = STANDARD,
):
    policy.eval()
    rng = np.random.default_rng(seed)
    ids = rng.choice([i for i in suite.tasks if i != omit], n)
    env = suite.trial(layouts(n, rng), ids)
    stimulus = np.zeros(n, dtype=int)
    if suite.rehearse_disturbances:
        env.hand[:] = rng.uniform([-110, -120, 60], [110, 96, 145], env.hand.shape)
        env.jaw[:] = rng.uniform(0.55, 1, n)
        stimulus = rng.choice([0, 0, 0, 0, 1, 2, 3, 4], n) * rng.choice([-1, 1], n)
        env.drop_progress[:] = np.where(rng.random(n) < 1 / 3, 0, rng.uniform(0.1, 0.6, n))
    forms = np.random.default_rng([seed, 41]).integers(policy.cfg.size, size=n)
    text = codes[ids, forms]
    sensor = Sensor("pixels", False, "gru", n)
    previous = np.zeros((n, 4), "f")
    if policy.cfg.loaded_start:
        rehearse_handoff(env, previous, seed)
    hidden = None
    images, motors, actions, geometry, masks, done, valid = [], [], [], [], [], [], []
    for _ in range(HORIZON):
        obs = sensor.observe(env, rng)
        p = motor(env, previous)
        label = suite.teacher(env)
        images.append(obs)
        motors.append(p)
        actions.append(label)
        geometry.append(
            np.column_stack(
                (
                    (env.subject - env.hand[:, :2]) / SCALE,
                    (env.goal - env.hand[:, :2]) / SCALE * env.place[:, None],
                    env.held == env.item,
                )
            ).astype("f")
        )
        masks.append(sensor.labels)
        done.append(env.complete)
        valid.append(~env.failed)
        act = label
        if beta < 1:
            out = policy(torch.from_numpy(obs[:, None]), torch.from_numpy(p[:, None]), text, hidden)
            hidden = out.hidden
            act = np.where(rng.random((n, 1)) < beta, label, out.action[:, 0].numpy())
        if suite.rehearse_disturbances:
            act = act + rng.normal(0, 0.055 if beta < 1 else 0.12, act.shape)
        previous = np.clip(act, -1, 1).astype("f")
        env.step(previous, stimulus, 27 if suite.rehearse_disturbances else 0)

    def batch(a):
        return torch.from_numpy(np.stack(a, 1))

    return Examples(
        batch(images),
        batch(motors),
        text,
        batch(actions),
        batch(geometry),
        batch(masks),
        batch(done),
        batch(valid),
    )


def optimize(policy: Policy, codes: Tensor, seed: int, omit: int, suite: Suite = STANDARD):
    """Train a prepared policy with the common corrective imitation schedule."""
    for _ in train_rounds(policy, codes, seed, omit, suite):
        pass


def train_rounds(
    policy: Policy, codes: Tensor, seed: int, omit: int, suite: Suite, *, extra_rounds: int = 0
):
    """Yield completed rounds so a study can record fixed intermediate weights."""
    cfg = policy.cfg
    opt = torch.optim.AdamW(
        [
            {
                "params": [
                    p for name, p in policy.named_parameters() if not name.startswith("encoder.")
                ]
            },
            {"params": list(policy.encoder.parameters()) if cfg.tune else []},
        ],
        lr=0.003,
    )
    rng = torch.Generator().manual_seed(seed)
    demo = collect(policy, codes, omit, seed * 1000, WORLDS * 2, 1.0, suite)
    for r in range(suite.rounds + extra_rounds):
        # Extra practice keeps the last rate and the optimizer state. Preserve
        # every update through the original endpoint for paired comparisons.
        scheduled = min(r, suite.rounds - 1)
        rate = 0.003 * min(1.0, 2 * (1 - scheduled / suite.rounds))
        opt.param_groups[0]["lr"] = rate
        opt.param_groups[1]["lr"] = rate * 0.03
        data = (
            demo
            if r == 0
            else collect(
                policy, codes, omit, seed * 1000 + r, WORLDS, max(0.0, 0.45 - r * 0.08), suite
            )
        )
        policy.train()
        for u in range(UPDATES):
            b = demo if u % 4 == 0 else data
            idx = torch.randint(len(b.text), (BATCH,), generator=rng)
            out = policy(b.images[idx], b.motors[idx], b.text[idx], None)
            motor_loss = (out.action - b.action[idx]).square().mean(-1)
            geometry = (out.geometry - b.geometry[idx]).square().mean(-1)
            masks = policy.cnn.segmentation(out.masks, b.masks[idx])
            valid = b.valid[idx]
            loss = ((motor_loss + 0.25 * geometry) * valid).sum() / valid.sum()
            loss = (
                loss
                + 0.5 * masks.mean()
                + 0.1 * F.binary_cross_entropy_with_logits(out.done, b.complete[idx].float())
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        yield r + 1


def fit(job: Job):
    torch.set_num_threads(1)
    start = monotonic()
    cfg = GRID[job.name]
    policy = Policy(cfg, job.seed)
    if cfg.language == "slots":
        codes = slots()[:, None].expand(-1, cfg.size, -1)
    else:
        codes = features()
        if cfg.language != "raw":
            reader = probe.load(cfg.language, job.seed, job.omit, cfg.size)
            policy.encoder.load_state_dict(reader.encoder.state_dict())
    optimize(policy, codes, job.seed, job.omit)
    seconds = round(monotonic() - start, 3)
    torch.save({"actor": policy.state_dict(), "seconds": seconds}, job.path)
    return job.run, seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(fit, jobs()):
            print(result, flush=True)
