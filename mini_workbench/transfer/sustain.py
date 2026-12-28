"""Re-evaluate same starts under the longer, centered direct hold criterion."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import torch

from .audit import evaluate
from .checks import load
from .commands import FINAL, PLACE, ROOT
from .parse import OTHER_ITEMS, fit
from .runs import CONFIRM_LAYOUT, jobs, write


def run(job):
    path, cfg, seed = job
    torch.set_num_threads(1)
    net = load(path, cfg)
    codes = fit(cfg, seed, "bge", len(OTHER_ITEMS))
    rows = []
    for mode, forms in (("oracle", (0,)), ("bge", (0, *FINAL))):
        for form in forms:
            for condition in ("clean", "sustain") if mode == "oracle" else ("sustain",):
                env = evaluate(
                    net,
                    CONFIRM_LAYOUT,
                    64,
                    form=form,
                    stress=condition,
                    codes=codes if mode == "bge" else None,
                )
                hold = ~env.place
                place = codes[env.ids[hold], form, :3].argmax(1) == PLACE
                rows.append(
                    {
                        "run": path.name,
                        "mode": mode,
                        "form": form,
                        "scenario": condition,
                        "n": int(hold.sum()),
                        "predicted_place": int(place.sum()) if mode == "bge" else 0,
                        "lift": int(env.lift[hold].sum()),
                        "release": int(env.released[hold].sum()),
                        "win": int(env.win[hold].sum()),
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [j for j in jobs("confirm") if j[1].fusion == "roles" and j[1].omit >= 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write(ROOT / "sustain.csv", [r for group in pool.map(run, tasks) for r in group])
