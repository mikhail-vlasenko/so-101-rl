"""Fresh-layout audit of verifier language and motor-policy dependence.

Hold the entire physical trajectory fixed when substituting canonical text
at the verifier alone. The actor still sees reserved wording. Models always
come from the corresponding loaded-start actor. Use inputs independent of
CNN channel order and GRU basis when scoring another policy.
"""

from concurrent.futures import ProcessPoolExecutor

import torch

from mini_workbench.followup.bank import MOTOR_TASKS, NAMES
from mini_workbench.followup.evaluate import Case
from mini_workbench.followup.train import Job, load
from mini_workbench.transfer.runs import write

from .audit import FIXED, Panel, counts, crossings, decisions
from .collect import policies
from .text import OUT, texts
from .traces import test_stream

FRESH = 64813
MODELS = (
    "actor",
    "plain",
    "both",
    "high",
    "reader",
    "reader_aux",
    "state",
    "agree",
    "triple",
    "high_paired",
    "blind",
    "dot",
    "reader_dot",
    "blind_gate",
    "dot_gate",
    "guard32",
    "guard64",
)


def score(job):
    torch.set_num_threads(1)
    original, extra = texts()
    rows = []
    for policy in ("loaded", "skip"):
        motor, _ = load(Job(policy, job.seed, job.omit))
        stream = test_stream(job, original, extra, FRESH, [Case(i) for i in MOTOR_TASKS])
        trace = stream.run(motor)[0]
        if policy == "loaded":
            panel = Panel(job, trace.inputs)
        literal = original[stream.env.requests, 0]
        truth = trace.labels.complete.numpy()
        length = len(truth) // len(MOTOR_TASKS)
        for text, prompts in (("reserved", trace.text), ("literal", literal)):
            predictions = panel.predict(trace._replace(text=prompts))
            for name in MODELS:
                if text == "literal" and name in (
                    "actor",
                    "blind",
                    "blind_gate",
                    "guard32",
                    "guard64",
                ):
                    continue
                result = decisions(crossings(predictions[name], FIXED), truth)
                for t in MOTOR_TASKS:
                    ix = slice(t * length, (t + 1) * length)
                    rows.append(
                        dict(
                            run=job.run,
                            actor=policy,
                            layout=FRESH,
                            instruction=text,
                            model=name,
                            task=NAMES[t],
                            n=length,
                            **counts(result, ix),
                        )
                    )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        write(OUT / "transfer.csv", [r for group in pool.map(score, policies()) for r in group])
