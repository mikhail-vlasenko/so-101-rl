"""Five longer clean runs. Cycle omissions once across the five seeds.

Replay the original optimizer and sampling streams through 4,800 updates.
Continue with fresh collections at the final rate. Keep evaluation counts
only. Readers, demos, deadlines and layout banks do not change at the join.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.dataset.motor import actor
from mini_workbench.followup import train
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.runs import INTEGRATION_SEEDS, UPDATES, write

from . import capacity, confirm, fit, score
from .task import TASKS, Everyday, guide
from .text import TOTAL, TRAIN


def jobs():
    return [
        fit.Job(seed, OMISSIONS[i % len(OMISSIONS)], "extended", "small", False)
        for i, seed in enumerate(INTEGRATION_SEEDS)
    ]


@torch.inference_mode()
def measure(job, policy, codes, r):
    policy.eval()
    rows = []
    for bank in confirm.BANKS:
        b = confirm.scenes(job, bank).run(policy, codes)
        for i in TASKS:
            rows.append(
                dict(
                    seed=job.seed,
                    omit=job.omit,
                    updates=r * UPDATES,
                    layout=bank,
                    **score.info(job, i),
                    **score.stats(b, b.group(i)),
                )
            )
    return rows


def run(job):
    torch.set_num_threads(1)
    x, _ = fit.features(job.backbone)
    net = fit.language(job, x)
    codes = fit.training_codes(job, net, x)
    with torch.no_grad():
        evaluation = net(x[: len(TASKS) * TOTAL]).reshape(len(TASKS), TOTAL, -1)
    policy = actor(job.seed, TRAIN, capacity.WIDE)
    suite = train.Suite(job.training, Everyday, guide, job.rounds)
    result = []
    for r in train.train_rounds(policy, codes, job.seed, job.omit, suite, extra_rounds=job.rounds):
        if r % 8 and r not in (36, 44, 52):
            continue
        rows = measure(job, policy, evaluation, r)
        result.extend(rows)
        print(job.seed, job.omit, r * UPDATES, sum(int(row["win"]) for row in rows), flush=True)
    return result


if __name__ == "__main__":
    capacity.RESULTS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(INTEGRATION_SEEDS)) as pool:
        write(
            capacity.RESULTS / "curves.csv", [r for group in pool.map(run, jobs()) for r in group]
        )
