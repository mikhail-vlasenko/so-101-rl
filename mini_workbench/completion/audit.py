"""Choose thresholds on separate layouts and wording, then score first stops.

Use the old 0.9/3 rule and two validation budgets. For a tie prefer fewer
false starts and then lower total delay. If no signal meets the budget,
abstain and count every successful episode as uncovered.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from mini_workbench.followup.bank import MOTOR_TASKS, NAMES
from mini_workbench.followup.evaluate import CONSECUTIVE, THRESHOLD
from mini_workbench.transfer.runs import write

from .collect import policies, read
from .guard import clearance_score, load_guard
from .models import GRID, encoders, features, restore
from .text import OUT
from .traces import STRESS, TEST


class Rule(NamedTuple):
    threshold: float
    consecutive: int


FIXED = Rule(THRESHOLD, CONSECUTIVE)
BUDGETS = {"cautious": (95, 3), "strict": (99, 1)}
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 0.99999, 0.999999)


def crossings(prob, rule):
    windows = np.lib.stride_tricks.sliding_window_view(prob, rule.consecutive, axis=1)
    passes = (windows > rule.threshold).all(-1)
    return np.where(passes.any(1), passes.argmax(1) + rule.consecutive - 1, -1)


def decisions(tick, truth):
    first = np.where(truth.any(1), truth.argmax(1), truth.shape[1])
    sent = tick >= 0
    valid = sent & truth[np.arange(len(truth)), tick]
    return {
        "win": truth.any(1),
        "fire": sent,
        "valid": valid,
        "early": sent & (tick < first),
        "within4": valid & (tick - first <= 4),
        "lag": np.where(valid, tick - first, 0),
    }


def counts(outcomes, rows):
    return {key: int(values[rows].sum()) for key, values in outcomes.items()}


def select(prob, truth):
    trials = []
    for k in (1, 2, 3, 5):
        minimum = np.lib.stride_tricks.sliding_window_view(prob, k, axis=1).min(-1)
        for threshold in THRESHOLDS:
            passes = minimum > threshold
            tick = np.where(passes.any(1), passes.argmax(1) + k - 1, -1)
            d = counts(decisions(tick, truth), slice(None))
            v = d["valid"]
            trials.append((v, v - d["fire"], -d["lag"], Rule(threshold, k)))
    selected = {"fixed": FIXED}
    for name, (precision, limit) in BUDGETS.items():
        allowed = [
            item
            for item in trials
            if item[0] > 0
            and item[0] * 100 >= precision * (item[0] - item[1])
            and -item[1] * 100 <= limit * len(truth)
        ]
        selected[name] = max(allowed)[-1] if allowed else Rule(1.0, 1)
    return selected


def combine(probs):
    # A first stop requires agreement on every one of the last k frames.
    probs["blind_gate"] = np.minimum(probs["actor"], probs["blind"])
    probs["dot_gate"] = np.minimum(probs["actor"], probs["reader_dot"])
    probs["agree"] = np.minimum(probs["high"], probs["reader_aux"])
    probs["triple"] = np.minimum(probs["agree"], probs["actor"])


class Panel:
    def __init__(self, job, inputs):
        self.readers = encoders(job)
        self.guards = {s: load_guard(job, s) for s in (32, 64)}
        self.models = {name: restore(job, name, inputs) for name in GRID}

    @torch.inference_mode()
    def predict(self, trace):
        p = {"actor": trace.baseline.numpy()}
        goals = [reader(trace.text) * 3 for reader in self.readers]
        for name, model in self.models.items():
            cfg = model.cfg
            x = features(trace.inputs, cfg)
            p[name] = model(x, goals[int(cfg.independent)])[0].sigmoid().numpy()
        for side, rgb in ((32, trace.inputs.rgb32), (64, trace.inputs.rgb64)):
            clear = clearance_score(self.guards[side], rgb)
            p[f"guard{side}"] = np.minimum(p["actor"], clear)
        combine(p)
        return p


def calibration(p, truth):
    prob = p.astype(np.float64).ravel()
    actual = truth.ravel()
    bins = np.minimum((prob * 10).astype(int), 9)
    err = np.bincount(bins, weights=prob - actual, minlength=10)
    top = bins == 9
    return {
        "frames": len(prob),
        "negative": int((~actual).sum()),
        "fp": int(((prob > THRESHOLD) & ~actual).sum()),
        "brier": round(np.square(prob - actual).mean(), 7),
        "ece": round(np.abs(err).sum() / len(prob), 7),
        "top": int(top.sum()),
        "top_positive": int(actual[top].sum()),
        "top_score": round(prob[top].sum(), 5),
    }


def assess(job):
    torch.set_num_threads(1)
    dev = read(job, "dev")
    panel = Panel(job, dev.inputs)
    tables = {"thresholds": [], "commands": [], "controls": [], "pairs": [], "calibration": []}
    rules = {}
    common = {"run": job.run, "seed": job.seed, "omit": NAMES[job.omit]}
    truth = dev.labels.complete.numpy()
    for name, prob in panel.predict(dev).items():
        rules[name] = select(prob, truth)
        for mode, rule in rules[name].items():
            score = counts(decisions(crossings(prob, rule), truth), slice(None))
            tables["thresholds"].append(
                dict(**common, model=name, mode=mode, **rule._asdict(), n=len(truth), **score)
            )
    for layout in TEST:
        for family in ("clean", "stress", "rim"):
            trace = read(job, f"{family}{layout}")
            truth = trace.labels.complete.numpy()
            exposed = trace.affected.numpy()
            for name, prob in panel.predict(trace).items():
                info = dict(**common, layout=layout, model=name)
                if family == "clean":
                    tables["calibration"].append(dict(**info, **calibration(prob, truth)))
                for mode, rule in rules[name].items():
                    outcomes = decisions(crossings(prob, rule), truth)
                    key = dict(**info, mode=mode)
                    if family == "rim":
                        yes, no = np.split(outcomes["fire"], 2)
                        good = np.split(outcomes["valid"], 2)[0]
                        tables["pairs"].append(
                            dict(
                                **key,
                                n=len(yes),
                                inside=int(good.sum()),
                                early_inside=int((yes & ~good).sum()),
                                outside=int(no.sum()),
                                correct_pair=int((good & ~no).sum()),
                            )
                        )
                        continue
                    cases = [NAMES[i] for i in MOTOR_TASKS] if family == "clean" else STRESS
                    width = len(truth) // len(cases)
                    for i, case in enumerate(cases):
                        rows = slice(i * width, (i + 1) * width)
                        row = dict(**key, case=case, n=width, **counts(outcomes, rows))
                        if family == "clean":
                            tables["commands"].append(row)
                        else:
                            invalid = outcomes["fire"] & ~outcomes["valid"]
                            tables["controls"].append(
                                dict(
                                    **row,
                                    exposed=int(exposed[rows].sum()),
                                    invalid_exposed=int((exposed & invalid)[rows].sum()),
                                )
                            )
    return tables


def export(results):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in results[0]:
        write(OUT / f"{name}.csv", [r for tables in results for r in tables[name]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        export(list(pool.map(assess, policies())))
