"""Can the frozen controller use a composed goal for the missing request?

Diagnostic only. Given the identity of the withheld task, add the two
adjacent trained corners of the object-by-side grid and subtract the
opposite one. Never use text from the missing corner to construct this
direction. For anchored models separately supply the ideal training
target. Neither intervention is a language interface.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from mini_workbench.followup.evaluate import Case
from mini_workbench.transfer.runs import write

from .fit import anchors, jobs, load
from .score import LAYOUTS, info, key, started, stats
from .task import INTENTS, OUT, TASKS
from .text import PLAIN, TOTAL, TRAIN


def neighbors(task):
    v, i, s = INTENTS[task]
    if s < 0:
        raise ValueError("Only directional requests have a missing corner")
    return [INTENTS.index((v, j, t)) for j, t in ((i, 1 - s), (1 - i, s), (1 - i, 1 - s))]


def compose(prototypes, task):
    a, b, c = neighbors(task)
    return F.normalize(prototypes[a] + prototypes[b] - prototypes[c], dim=0)


@torch.inference_mode()
def score(job):
    torch.set_num_threads(1)
    policy, reader, x, _ = load(job)
    z = reader(x[: len(TASKS) * TOTAL]).reshape(len(TASKS), TOTAL, -1)
    prototypes = F.normalize(z[:, :TRAIN].mean(1))
    held = job.omissions
    prototypes[held] = torch.nan
    codes = torch.full((len(TASKS), 2, z.shape[-1]), torch.nan)
    ideal = anchors(job.seed)
    for i in held:
        codes[i, 0] = compose(prototypes, i)
        codes[i, 1] = ideal[i]
    modes = ["compose", "ideal"] if job.anchored else ["compose"]
    cases = [Case(i) for mode in modes for i in held]
    rows = []
    for layout in LAYOUTS:
        b = started(layout, cases, job.omit, 0, 1)
        b.forms = np.repeat(np.arange(len(modes)), len(held) * b.n)
        b.run(policy, codes)
        for j, case in enumerate(cases):
            i = case.task
            mode = j // len(held)
            target = codes[i, mode]
            similarity = (z[i, TRAIN : TRAIN + PLAIN] @ target).mean()
            rows.append(
                dict(
                    **key(job),
                    **info(job, i),
                    layout=layout,
                    source=modes[mode],
                    cosine=round(float(similarity), 6),
                    **stats(b, b.group(j)),
                )
            )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        write(OUT / "analogy.csv", [r for group in pool.map(score, jobs()) for r in group])
