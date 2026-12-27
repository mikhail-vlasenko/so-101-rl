"""Build paired rollout caches from the twenty frozen loaded-start actors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
import torch

from mini_workbench.followup.bank import MOTOR_TASKS
from mini_workbench.followup.evaluate import Case
from mini_workbench.followup.train import jobs, load

from .text import CACHE, independent_reader, texts
from .traces import (
    DEV,
    TEST,
    Inputs,
    Labels,
    Trace,
    stress_cases,
    test_stream,
    train_stream,
)

CHUNKS = 5


def policies():
    return [job for job in jobs() if job.name == "loaded"]


def join(rows):
    return type(rows[0])(*(torch.cat(tensors) for tensors in zip(*rows, strict=True)))


def batch(traces):
    return Trace(
        join([r.inputs for r in traces]),
        join([r.labels for r in traces]),
        torch.cat([r.text for r in traces]),
        torch.cat([r.baseline for r in traces]),
        torch.cat([r.affected for r in traces]),
    )


def calibration_cases(omit):
    # Only seen requests and novel validation wording. Do not exploit
    # counterfactual frequencies or intervention labels for threshold choice.
    return [Case(i) for i in MOTOR_TASKS if i != omit]


def make(job):
    torch.set_num_threads(1)
    start = monotonic()
    original, extra = texts()
    actor, _ = load(job)
    path = CACHE / job.run
    path.mkdir(parents=True, exist_ok=True)
    reader = independent_reader(job, original, extra)
    torch.save(reader.state_dict(), path / "reader.pt")
    for chunk in range(CHUNKS):
        base, hard, other = train_stream(job, original, chunk)
        clean, alt = base.run(actor)
        changed, _ = hard.run(actor, replay=base.actions)
        np.testing.assert_array_equal(base.env.obj, base.alt.obj)
        np.testing.assert_array_equal(base.env.hand, base.alt.hand)
        torch.save((clean, changed, other, alt), path / f"train{chunk}.pt")
    dev = test_stream(job, original, extra, DEV, calibration_cases(job.omit))
    torch.save(dev.run(actor)[0], path / "dev.pt")
    for layout in TEST:
        clean = test_stream(job, original, extra, layout, [Case(i) for i in MOTOR_TASKS])
        torch.save(clean.run(actor)[0], path / f"clean{layout}.pt")
        stress = test_stream(job, original, extra, layout, stress_cases(job.omit))
        torch.save(stress.run(actor)[0], path / f"stress{layout}.pt")
        # Same teacher and actions for the two sides of the boundary.
        control = test_stream(job, original, extra, layout, [Case(job.omit, "inside")])
        twin = test_stream(job, original, extra, layout, [Case(job.omit, "outside")])
        inside, _ = control.run(actor, teacher=True)
        outside, _ = twin.run(actor, replay=control.actions)
        torch.testing.assert_close(inside.inputs.motor, outside.inputs.motor, rtol=0, atol=0)
        if not inside.labels.complete.any(1).all() or outside.labels.complete.any():
            raise ValueError("Rim pair did not straddle the goal")
        torch.save(batch([inside, outside]), path / f"rim{layout}.pt")
    return job.run, round(monotonic() - start, 2)


def read(job, key):
    with torch.serialization.safe_globals([Inputs, Labels, Trace]):
        return torch.load(CACHE / job.run / f"{key}.pt", weights_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(make, policies()):
            print(item, flush=True)
