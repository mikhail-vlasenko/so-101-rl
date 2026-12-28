"""First-stop objective and extra wording on clean on-policy demonstrations.

Use only supported goals for supervised fitting and rule calibration.
Two supplemental frames go to fitting, two to calibration. The eight
ordinary frames and separate speaker examples never enter either stage.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.completion import audit
from mini_workbench.followup.evaluate import Gate
from mini_workbench.transfer.runs import write

from . import capacity, score
from . import completion as done
from .task import CORE, TASKS
from .text import PLAIN, TOTAL, TRAIN

EXTRA = (164093, 139631)
CALIBRATE = (273491, 415939)
FINAL = (865407, 940563)


def speaker_test(job, policy, z, ids):
    data = []
    for layout in FINAL:
        b, ix = score.speaker_scenes(layout, job.omit, ids)
        monitor = done.Monitor(policy)
        b.run(monitor, z[None].expand(len(CORE), -1, -1))
        selected = np.concatenate(ix)
        data.append(
            (
                torch.stack(monitor.frames, 1)[selected],
                b.prob[selected],
                b.truth[selected],
                b.env.requests[selected],
                z[b.forms[selected]],
            )
        )
    return join(data)


def join(batches):
    x, p, t, i, goals = zip(*batches, strict=True)
    return done.Batch(
        torch.cat(x), np.concatenate(p), np.concatenate(t), np.concatenate(i), torch.cat(goals)
    )


def checkpoint(job):
    return capacity.ROOT / f"decision-{job.seed}-{job.omit}.pt"


def combine(actor, mlp, risk):
    return {
        "actor": actor,
        "extra": mlp,
        "risk": risk,
        "agreement": torch.minimum(mlp, risk),
        "veto": torch.minimum(actor, risk),
    }


@torch.inference_mode()
def signals(batch, models):
    raw = torch.from_numpy(batch.prob)
    p = [torch.cat([m(x)[0].sigmoid() for x in batch.x.split(128)]) for m in models]
    return {k: v.numpy() for k, v in combine(raw, *p).items()}


class Detector:
    """Advisory CPU decision for one batch of new prompts on a frozen actor.

    Instantiate anew on each prompt change. Call step once per observation,
    before applying the proposed action. A signal fires at most once per
    trajectory. The caller owns any timeout and any response to the signal.
    """

    def __init__(self, models, head, rule, n):
        self.models = models
        self.head = head
        self.rule = rule
        self.gate = Gate(n)
        self.tick = 0

    @classmethod
    def load(cls, job, head, budget, n):
        saved = torch.load(checkpoint(job), weights_only=True)
        models = []
        for state in saved["models"]:
            m = done.StopHead(state["input.0.weight"].shape[1], False)
            m.load_state_dict(state)
            models.append(m.eval())
        rule = audit.Rule(*saved["rules"][head][budget])
        return cls(models, head, rule, n)

    @torch.inference_mode()
    def step(self, out, proprio, text):
        if out.done.shape != (len(self.gate.tick), 1):
            raise ValueError("Expected a single decision frame per trajectory")
        features = done.evidence(out, proprio, text)
        p = [model(features)[0].sigmoid() for model in self.models]
        value = combine(out.done[:, 0].sigmoid(), *p)[self.head].numpy()
        fired = self.gate.observe(self.tick, value, *self.rule)
        self.tick += 1
        return value, fired


def train_heads(job, policy, codes):
    nominal = done.collect(job, policy, codes, done.FIT_BANKS[:2], job.training, 0, TRAIN)
    extra = done.collect(job, policy, codes, EXTRA, job.training, TOTAL - 2, 2)
    data = join((nominal, extra))
    del nominal, extra
    return [done.learn(data, job.seed, False, utility=mode) for mode in (False, True)]


def assess(job):
    policy, codes, z, ids = done.frozen(job)
    models = train_heads(job, policy, codes)
    dev = done.collect(job, policy, codes, CALIBRATE, job.training, TRAIN + PLAIN, 2)
    rules = {k: audit.select(p, dev.truth) for k, p in signals(dev, models).items()}
    del dev
    torch.save(
        {
            "models": [m.state_dict() for m in models],
            "rules": {k: {b: tuple(r) for b, r in v.items()} for k, v in rules.items()},
        },
        checkpoint(job),
    )
    test = done.collect(job, policy, codes, FINAL, TASKS, TRAIN, PLAIN)
    rows = done.results(job, "ordinary", test, signals(test, models), rules)
    del test
    speakers = speaker_test(job, policy, z, ids)
    rows.extend(done.results(job, "speaker", speakers, signals(speakers, models), rules))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    done.OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        write(
            done.OUT / "decision.csv",
            [r for group in pool.map(assess, capacity.folds()) for r in group],
        )
