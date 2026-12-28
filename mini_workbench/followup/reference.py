"""Retest the previous six-command roles actors on the new paired requests.

These frozen actors have no completion head. Evaluate just the commands they
support, stopping at the original terminal. Use their exact fields or the
new offline decoders without changing the requested item or destination.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mini_workbench.transfer.checks import load
from mini_workbench.transfer.commands import SIDE_TASKS
from mini_workbench.transfer.desk import HORIZON, Desk
from mini_workbench.transfer.runs import layout_seed, write
from mini_workbench.transfer.sensors import Sensor, motor
from research.transfer_contact import jobs, run_path
from research.transfer_review import FRESH

from . import probe
from .bank import NAMES, OUT, SIZES, features
from .evaluate import Case, Rollout, decoded_slots
from .train import slots


@torch.inference_mode()
def replay(job):
    torch.set_num_threads(1)
    _, cfg, seed = job
    path = run_path(*job)
    policy = load(path, cfg)
    x = features()
    inputs = {"exact": slots()[:, None].expand(-1, x.shape[1], -1)}
    for kind in ("linear", "mlp"):
        reader = probe.load(kind, seed, cfg.omit, SIZES[-1])
        inputs[kind] = decoded_slots(reader, x)
    rows = []
    for layout in (layout_seed(seed), FRESH):
        paired = Rollout(layout, [Case(i) for i in SIDE_TASKS], cfg.omit)
        for mode, codes in inputs.items():
            env = Desk(paired.env.layout, paired.env.ids, width_grip=True)
            sensor = Sensor(cfg.view, cfg.color, cfg.memory, env.n)
            rng = np.random.default_rng(layout)
            prev = np.zeros((env.n, 4), "f")
            hidden = None
            text = codes[paired.actor_ids, paired.forms]
            for _ in range(HORIZON):
                obs = sensor.observe(env, rng)
                p = motor(env, prev)
                act, hidden, _ = policy(
                    torch.from_numpy(obs[:, None]), torch.from_numpy(p[:, None]), text, hidden
                )
                prev = act[:, 0].clamp(-1, 1).numpy()
                env.step(prev, np.zeros(env.n), 0)
            for j, i in enumerate(SIDE_TASKS):
                group = paired.group(j)
                rows.append(
                    {
                        "run": path.name,
                        "seed": seed,
                        "omit": NAMES[cfg.omit],
                        "layout": layout,
                        "input": mode,
                        "task": NAMES[i],
                        "n": paired.n,
                        "win": env.win[group].sum(),
                        "wrong": env.wrong[group].sum(),
                        "opposite": env.opposite[group].sum(),
                    }
                )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        selected = [job for job in jobs() if job[0] == "rgb"]
        write(OUT / "reference.csv", [r for group in pool.map(replay, selected) for r in group])
