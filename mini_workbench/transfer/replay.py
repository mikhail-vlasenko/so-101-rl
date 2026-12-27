"""Embed paired evaluation trajectories in the offline replay page.

The comparisons take the first paired layout with the named contrast.
This is targeted failure inspection. See the count tables for frequencies.
"""

from __future__ import annotations

import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .archive import OUT
from .audit import evaluate
from .camera import render
from .checks import load
from .commands import COMMANDS
from .desk import BIN, HALF, Desk
from .parse import fit
from .runs import jobs, layout_seed

TEMPLATE = Path("research/transfer/replay.html")


def replay(name: str, task: int, stress: str, contexts: int | None, form: int):
    path, cfg, seed = next(j for j in jobs(name.split("-")[0]) if j[0].name == name)
    model = load(path, cfg)
    codes = None if contexts is None else fit(cfg, seed, "bge", contexts)
    trace = []
    env = evaluate(
        model, layout_seed(seed), 64, form=form, stress=stress, codes=codes, only=task, trace=trace
    )
    return env, trace, cfg


def pack(result, i: int, title: str, name: str):
    env, trace, cfg = result
    scene = Desk(env.layout.take(np.array([i])), env.ids[[i]])
    frames = []
    images = []
    for hand, jaw, objects, held, won, intervened, obs in trace:
        scene.hand[0] = hand[i]
        scene.jaw[0] = jaw[i]
        scene.obj[0] = objects[i]
        if cfg.view == "wrist":
            image, _ = render(scene, True, cfg.color)
            images.append(image[0, ::-1])
        frames.append(
            [
                *hand[i].tolist(),
                float(jaw[i]),
                *objects[i].flatten().tolist(),
                int(held[i]),
                int(won[i]),
                int(intervened[i]),
                *obs[i, :, 2].tolist(),
            ]
        )
    strip = ""
    if images:
        png = BytesIO()
        Image.fromarray(np.hstack(images)).save(png, format="PNG")
        strip = b64encode(png.getvalue()).decode("ascii")
    return {
        "title": title,
        "run": name,
        "frames": np.round(frames, 3).tolist(),
        "win": bool(env.win[i]),
        "strip": strip,
    }


def comparison(
    a: str,
    b: str,
    titles: tuple[str, str],
    task: int,
    stress: str = "clean",
    readers: tuple[int | None, int | None] = (None, None),
    form: int = 0,
):
    first = replay(a, task, stress, readers[0], form)
    second = replay(b, task, stress, readers[1], form)
    x, _, cfg = first
    y = second[0]
    np.testing.assert_array_equal(x.layout.items, y.layout.items)
    np.testing.assert_array_equal(x.trays, y.trays)
    contrast = ~x.win & y.win & x.grasp
    if stress == "slip":
        contrast &= x.intervened & y.intervened
    if stress == "sustain":
        contrast &= x.released
    if not contrast.any():
        raise ValueError(f"No matching contrast in {a} and {b}")
    i = int(np.flatnonzero(contrast)[0])
    seed = int(a.rsplit("-", 1)[1])
    return {
        "seed": seed,
        "layoutSeed": layout_seed(seed),
        "command": COMMANDS[task].prompt(form),
        "layout": i,
        "goal": int(x.side[i]) if x.place[i] else -1,
        "trays": x.trays[i].tolist(),
        "red": int(x.layout.red[i]) if cfg.color else -1,
        "yaw": x.layout.yaw[i].tolist(),
        "subject": int(x.item[i]),
        "models": [pack(first, i, titles[0], a), pack(second, i, titles[1], b)],
    }


def cases():
    return [
        comparison(
            "grounded-00-11",
            "grounded-00-11",
            ("Coupled captions", "Independent examples"),
            2,
            readers=(0, 12),
        ),
        comparison("state-06-11", "crop-01-11", ("All positions", "Visible positions"), 2),
        comparison(
            "ladder-05-11",
            "ladder-03-11",
            ("Recurrent controller", "Feedforward controller"),
            8,
            "slip",
        ),
        comparison(
            "confirm-06-81",
            "confirm-06-81",
            ("BGE reader", "Exact hold command"),
            0,
            "sustain",
            readers=(12, None),
            form=6,
        ),
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    payload = json.dumps(
        {"half": HALF.tolist(), "bin": BIN.tolist(), "cases": cases()}, separators=(",", ":")
    )
    html = TEMPLATE.read_text().replace("../transfer_report.md", "../transfer_rerun.md")
    prefix, remainder = html.split('<script type="application/json" id="data">')
    _, suffix = remainder.split("</script>", 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / TEMPLATE.name).write_text(
        prefix + '<script type="application/json" id="data">' + payload + "</script>" + suffix
    )
