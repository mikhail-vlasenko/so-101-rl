"""Visual veto of local rim overhangs, independent of language and motor history.

Train on all nominal and perturbed frames from the same actor as the other
verifiers. The target is purely planar and includes objects still in transit.
At inference a shared per-object detector sees only mask summaries. The
highest risk across the two objects can suppress the actor's signal.
"""

from concurrent.futures import ProcessPoolExecutor

import torch
from torch import nn
from torch.nn import functional as F

from .collect import CHUNKS, policies, read
from .text import CACHE


def objects(rgb):
    # vision.image_evidence stores three six-value mask summaries followed
    # by two five-value margin summaries. Share weights across object types.
    boxes = rgb[..., :18].unflatten(-1, (3, 6))
    tray = boxes[..., 2:, :].expand_as(boxes[..., :2, :])
    gap = rgb[..., 18:].unflatten(-1, (2, 5))
    return torch.cat((boxes[..., :2, :], tray, gap), -1)


def targets(state):
    # The last four privileged features are distances in 15 mm units
    # clipped at ±2. Only score overhangs within 30 mm of containment.
    clearance = state[..., -4:].unflatten(-1, (2, 2)).amax(-1)
    return (clearance > -2) & (clearance < 0)


def detector():
    return nn.Sequential(
        nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def fit(job):
    torch.set_num_threads(1)
    examples = []
    for chunk in range(CHUNKS):
        base, hard, _, _ = read(job, f"train{chunk}")
        for data in (base.inputs, hard.inputs):
            examples.append((data.rgb32, data.rgb64, targets(data.state)))
    low, high, labels = (torch.cat(column) for column in zip(*examples, strict=True))
    y = labels.flatten().float()
    for side, rgb in ((32, low), (64, high)):
        x = objects(rgb).flatten(0, 2)
        torch.manual_seed(job.seed)
        model = detector()
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        rng = torch.Generator().manual_seed(job.seed)
        for _ in range(800):
            idx = torch.randint(len(x), (512,), generator=rng)
            loss = F.binary_cross_entropy_with_logits(model(x[idx])[:, 0], y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(model.state_dict(), CACHE / job.run / f"guard{side}.weights")
    return job.run


def load_guard(job, side):
    model = detector()
    model.load_state_dict(torch.load(CACHE / job.run / f"guard{side}.weights", weights_only=True))
    return model.eval()


def clearance_score(model, rgb):
    return (-model(objects(rgb)).squeeze(-1).amax(-1)).sigmoid().numpy()


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        for run in pool.map(fit, policies()):
            print(run, flush=True)
