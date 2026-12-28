"""Isolate the verb-label imbalance created by adding placement contexts."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .audit import evaluate
from .checks import load
from .commands import COMMANDS, HOLD, ITEM, ITEMS, ROOT, SIDE_TASKS, SIDES, TARGET, VERB
from .parse import OTHER_ITEMS, decode, train_reader
from .phrases import BGE, BGE_REVISION, encode
from .runs import CONFIRM_LAYOUT, jobs, write

FORMS = (
    ("I'd like the {item} in the air.", "I'd like the {item} in the {target} tray."),
    ("Lift the {item} and keep it there.", "Lift the {item} and drop it in the {target} tray."),
    (
        "Pick up the {item} and don't put it back down.",
        "Pick up the {item} and put it down in the {target} bin.",
    ),
    (
        "Hold the {item} for me until I ask you to let go.",
        "Carry the {item} for me and release it into the {target} tray.",
    ),
)


def texts() -> np.ndarray:
    return np.array(
        [
            [
                pair[int(c.verb != HOLD)].format(item=ITEMS[c.item], target=SIDES[c.target])
                for pair in FORMS
            ]
            for c in (COMMANDS[i] for i in SIDE_TASKS)
        ]
    )


def cache(local: bool):
    torch.set_num_threads(2)
    prompts = texts()
    vectors, _ = encode(prompts, ROOT / "bge" if local else BGE, BGE_REVISION, True)
    np.savez(ROOT / "verbs.npz", prompts=prompts, bge=vectors, revision=BGE_REVISION)


def run(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    with np.load(ROOT / "verbs.npz") as data:
        if not np.array_equal(data["prompts"], texts()) or data["revision"] != BGE_REVISION:
            raise ValueError("Refresh the verb cache")
        features = torch.from_numpy(data["bge"])
    rows = []
    for masked in (False, True):
        model, _ = train_reader(cfg, seed, "bge", len(OTHER_ITEMS), 1, masked)
        codes = torch.zeros(len(COMMANDS), len(FORMS), 9)
        codes[list(SIDE_TASKS)] = decode(model, features.flatten(0, 1), False).reshape(
            len(SIDE_TASKS), len(FORMS), -1
        )
        for f in range(len(FORMS)):
            env = evaluate(net, CONFIRM_LAYOUT, 64, form=f, codes=codes, stress="sustain")
            v, i, d = [t.argmax(1).numpy() for t in codes[:, f].split((3, 2, 4), -1)]
            correct = (v == VERB) & (i == ITEM) & ((TARGET < 0) | (d == TARGET))
            for task, mask in (
                ("hold", ~env.place),
                ("familiar", env.place & (env.ids != cfg.omit)),
                ("withheld", env.ids == cfg.omit),
            ):
                ids = np.unique(env.ids[mask])
                rows.append(
                    {
                        "run": path.name,
                        "masked": masked,
                        "form": f,
                        "task": task,
                        "commands": len(ids),
                        "verb": int((v[ids] == VERB[ids]).sum()),
                        "parsed": int(correct[ids].sum()),
                        "n": int(mask.sum()),
                        "win": int(env.win[mask].sum()),
                        "wrong": int(env.wrong[mask].sum()),
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.cache:
        cache(args.local)
    else:
        tasks = [j for j in jobs("confirm") if j[1].fusion == "roles" and j[1].omit >= 0]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            write(ROOT / "verbs.csv", [r for group in pool.map(run, tasks) for r in group])
