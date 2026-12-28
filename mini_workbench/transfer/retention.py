"""Post-confirmation counterfactuals on the frozen BGE-to-role pipeline."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn import functional as F

from .audit import evaluate
from .checks import load
from .commands import FINAL, ITEM, ROOT, TARGET, VERB
from .parse import OTHER_ITEMS, fit
from .runs import CONFIRM_LAYOUT, jobs, write


def discrete(codes: torch.Tensor) -> torch.Tensor:
    """Harden each predicted field independently. No goal labels enter here."""
    return torch.cat(
        [F.one_hot(t.argmax(-1), t.shape[-1]) for t in codes.split((3, 2, 4), -1)], -1
    ).float()


def run(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    rows = []
    count = len(OTHER_ITEMS)
    for contexts, repeats in ((0, 1), (1, count), (count, 1)):
        scores = fit(cfg, seed, "bge", contexts, repeats)
        hard = discrete(scores)
        for form in (0, *FINAL):
            v, i, d = [t.argmax(1).numpy() for t in hard[:, form].split((3, 2, 4), -1)]
            correct = (v == VERB) & (i == ITEM) & ((TARGET < 0) | (d == TARGET))
            for mode, codes in (("soft", scores), ("hard", hard)):
                test = evaluate(net, CONFIRM_LAYOUT, 64, form=form, codes=codes)
                for group, mask in (
                    ("hold", ~test.place),
                    ("familiar", test.place & (test.ids != cfg.omit)),
                    ("withheld", test.ids == cfg.omit),
                ):
                    rows.append(
                        {
                            "run": path.name,
                            "form": form,
                            "contexts": contexts,
                            "repeats": repeats,
                            "mode": mode,
                            "task": group,
                            "n": int(mask.sum()),
                            "parsed": int(correct[test.ids[mask]].sum()),
                            "wrong": int(test.wrong[mask].sum()),
                            "win": int(test.win[mask].sum()),
                        }
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [j for j in jobs("confirm") if j[1].fusion == "roles" and j[1].omit >= 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write(ROOT / "retention.csv", [r for group in pool.map(run, tasks) for r in group])
