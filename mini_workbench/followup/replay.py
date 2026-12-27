"""Pack illustrative frozen traces for an offline viewer.

Select the first matching start in the stated fixed run, never a checkpoint
by test score. The four heatmaps show contributions to each query's image
centroid. Each is scaled independently for display. They are not saliency.
"""

import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mini_workbench.transfer.desk import BIN, HALF, HORIZON
from mini_workbench.transfer.drops import DropClock
from mini_workbench.transfer.pixels import GRID, patches
from mini_workbench.transfer.runs import layout_seed

from .bank import OUT, features, prompts
from .evaluate import CONSECUTIVE, THRESHOLD, Case, Rollout
from .train import Job, load

SEED = 201
LAYOUT = layout_seed(SEED)
OMIT = 2


def rollout(name, task, test="clean", *, source=None, warm=False):
    job = Job(name, SEED, OMIT)
    policy, _ = load(job)
    b = Rollout(LAYOUT, [Case(task, test)], OMIT)
    hidden = None
    if source is not None:
        snap = source.snapshots["gate"]
        snap.restore(b.env, b.prev, slice(None))
        if warm:
            hidden = snap.history
    drop = DropClock(b.n, "halfway") if test == "halfway" else None
    b.run(policy, features(), drop=drop, hidden=hidden, trace=True)
    return policy, b


def strip(pixels):
    png = BytesIO()
    Image.fromarray(np.hstack(pixels)).save(png, format="PNG")
    return b64encode(png.getvalue()).decode("ascii")


def pack(result, i, title, note, end=None):
    policy, b = result
    env = b.env
    frames, images, weights = [], [], []
    for rgb, p, truth, hand, obj, held, jaw, intervention, w in b.trace[:end]:
        images.append(rgb[i])
        weights.append(w[i])
        frames.append(
            [
                *hand[i].tolist(),
                *obj[i].ravel().tolist(),
                int(held[i]),
                float(jaw[i]),
                float(p[i]),
                int(truth[i]),
                int(intervention[i]),
            ]
        )
    pixels = np.stack(images)
    x = torch.from_numpy(patches(pixels)).float() / 128 - 1
    # Match SpatialCNN.pool. Each map's mass has its own denominator
    # before policy.forward mixes it with the other three.
    maps = policy.cnn.conv(x)[..., :4].sigmoid() * policy.cnn.window
    maps = maps.transpose(-1, -2)
    w = torch.from_numpy(np.stack(weights))
    heat = w @ (maps / (maps.sum(-1, keepdim=True) + 0.1))
    heat = heat / heat.amax(-1, keepdim=True).clamp_min(1e-8)
    maps = (255 * heat).byte().reshape(-1, 4, GRID, GRID).numpy()
    task = int(env.requests[i])
    return {
        "title": title,
        "note": note,
        "run": Job(policy.cfg.language, SEED, OMIT).run,
        "layout": int(i),
        "prompt": prompts()[task, b.forms[i]],
        "trays": env.trays[i].tolist(),
        "yaw": env.layout.yaw[i].tolist(),
        "frames": np.round(frames, 5).tolist(),
        "weights": np.round(w.numpy(), 4).tolist(),
        "rgb": strip(pixels[:, ::-1]),
        "heat": strip(maps[:, :, ::-1].reshape(-1, 4 * GRID, GRID)),
        "fire": int(b.gate.tick[i]),
        "first": int(env.first[i]),
    }


def first(mask):
    return int(np.flatnonzero(mask)[0])


@torch.inference_mode()
def cases():
    clean = rollout("linear", OMIT)
    b = clean[1]
    yield pack(
        clean,
        first(b.gate.valid),
        "01   /   Settled placement",
        "Watch the gap between release, sustained placement and the first stop signal.",
    )
    yield pack(
        clean,
        first(b.events["wrong"]),
        "02   /   Wrong lift",
        "The request names the sponge. Lifting the brick invalidates this start even if the arm keeps moving.",
    )
    rim = rollout("linear", OMIT, "rim")
    b = rim[1]
    i = first(
        b.events["affected"]
        & (b.gate.tick >= 0)
        & ~b.gate.valid
        & b.negative["rim"][np.arange(b.n), b.gate.tick]
    )
    yield pack(
        rim,
        i,
        "03   /   Rim false alarm",
        "After release we move one edge 5 mm beyond the tray. The stop signal fires on a failed placement.",
    )
    slip = rollout("linear", OMIT, "halfway")
    b = slip[1]
    i = first(b.events["affected"] & (b.env.first > HORIZON))
    yield pack(
        slip,
        i,
        "04   /   Late recovery",
        "Contact breaks halfway across. The actor eventually delivers after the 40-tick deadline. Stop decisions are audited only through tick 40.",
    )
    chain = rollout("mlp", 8)
    b = chain[1]
    i = first((b.env.first > 0) & (b.env.first <= HORIZON))
    yield pack(
        chain,
        i,
        "05   /   One prompt, two actions",
        "The first touch needs two open-jaw readings. Only the subsequent centered hold completes this request.",
    )
    hold = rollout("linear", 0)
    source = hold[1]
    reset = rollout("linear", OMIT, source=source)
    warm = rollout("linear", OMIT, source=source, warm=True)
    i = first(
        source.gate.valid
        & reset[1].lost_load
        & reset[1].gate.valid
        & (warm[1].gate.tick >= 0)
        & ~warm[1].gate.valid
    )
    yield pack(
        hold,
        i,
        "06   /   First prompt",
        "Both following cases start at this hold signal with identical object, jaw and hand state.",
        int(source.gate.tick[i]) + 1,
    )
    yield pack(
        reset,
        i,
        "07   /   Second prompt · reset",
        "Resetting the GRU loses the load. The controller picks it up again and eventually delivers.",
    )
    yield pack(
        warm,
        i,
        "08   /   Second prompt · keep memory",
        "Same handoff, now with the previous GRU memory. Compare the first stop signal with the placement truth.",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = json.dumps(
        {
            "layout": LAYOUT,
            "bin": BIN.tolist(),
            "half": HALF.tolist(),
            "cases": list(cases()),
            "threshold": THRESHOLD,
            "k": CONSECUTIVE,
            "horizon": HORIZON,
        },
        separators=(",", ":"),
    )
    html = Path(__file__).with_name("viewer.html").read_text()
    (OUT / "replay.html").write_text(html.replace("<!--DATA-->", data))
