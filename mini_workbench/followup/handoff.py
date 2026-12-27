"""Additional layout bank for the exploratory loaded-start comparison.

The two prompts use the same held-out phrasings as the main audit with a
fresh layout association. Keep the full grid on the two historical banks.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.transfer.commands import ITEM
from mini_workbench.transfer.runs import write

from .bank import OUT, features
from .evaluate import Case, Rollout
from .score import chaining
from .train import jobs, load

LAYOUT = 54287


def test_handoff(job):
    torch.set_num_threads(1)
    policy, _ = load(job)
    x = features()
    source = Rollout(LAYOUT, [Case(int(ITEM[job.omit]))], job.omit).run(policy, x)
    rows = []
    for kind in ("gate", "carry_memory", "oracle"):
        r = chaining(policy, x, job, LAYOUT, kind, source, 0)
        rows.append(dict(run=job.run, layout=LAYOUT, **r))
    return rows


if __name__ == "__main__":
    pairs = [job for job in jobs() if job.name in ("linear", "loaded")]
    with ProcessPoolExecutor(4) as pool:
        write(OUT / "handoff.csv", [r for group in pool.map(test_handoff, pairs) for r in group])
