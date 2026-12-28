"""Record two paired examples for the architecture section of the HTML explainer.

Run python -m mini_workbench.everyday.trace after everyday.decision. Commit the
small trace beside the capacity tables so rebuilding the HTML needs no weights.
"""

import json

import numpy as np
import torch

from mini_workbench.followup.evaluate import Case
from mini_workbench.transfer.camera import PALETTE
from mini_workbench.transfer.desk import HORIZON

from . import capacity, completion, decision, score, text
from .task import NAMES


def values(x):
    return np.round(x.numpy().astype(float), 5).tolist()


@torch.inference_mode()
def record():
    job = capacity.folds()[0]
    actor, codes, _, _ = completion.frozen(job)
    bank = decision.FINAL[0]
    cases = [Case(NAMES.index(task)) for task in ("place_sponge_right", "carry_sponge_right")]
    rollout = score.started(bank, cases, job.omit, text.TRAIN, text.PLAIN)
    scene = 3
    rows = [rollout.group(i).start + scene for i in range(len(cases))]
    detector = decision.Detector.load(job, "veto", "fixed", len(rollout.prev))
    recorded = []

    def observe(obs, motors, goals, hidden):
        out = actor(obs, motors, goals, hidden)
        if len(recorded) <= HORIZON:
            veto, _ = detector.step(out, motors, goals)
            recorded.append((motors[rows, 0], out.action[rows, 0], out.hidden[rows], veto[rows]))
        return out

    rollout.run(observe, codes, trace=True)
    examples = []
    for i, row in enumerate(rows):
        frames = []
        for t, (motors, actions, hidden, veto) in enumerate(recorded):
            rgb, *_, weights = rollout.trace[t]
            matches = (rgb[row, :, :, None] == PALETTE).all(-1)
            if not matches.any(-1).all():
                raise ValueError("Trace requires the clean wrist palette")
            frames.append(
                {
                    "rgb": "".join(map(str, matches.argmax(-1).flat)),
                    "query": values(torch.from_numpy(weights[row])),
                    "state": values(hidden[i]),
                    "motor": values(motors[i]),
                    "action": values(actions[i].clip(-1, 1)),
                    "actor": float(rollout.prob[row, t]),
                    "veto": float(veto[i]),
                    "valid": bool(rollout.truth[row, t]),
                }
            )
        examples.append(
            {
                "prompt": text.phrases()[cases[i].task, rollout.forms[row]],
                "actor": int(rollout.gate.tick[row]),
                "veto": int(detector.gate.tick[row]),
                "frames": frames,
            }
        )
    return {
        "seed": job.seed,
        "omit": job.omit,
        "bank": bank,
        "scene": scene,
        "palette": PALETTE.astype(int).tolist(),
        "examples": examples,
    }


if __name__ == "__main__":
    (capacity.RESULTS / "trace.json").write_text(
        json.dumps(record(), separators=(",", ":"), allow_nan=False) + "\n"
    )
