"""Generate the matched-pose comparison from review_wrist_wide in CPU MuJoCo with EGL."""
import os
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
import pytest

from research.wrist_table import resize_sponge, wrist_scene


@pytest.mark.skipif("WRIST_WIDE" not in os.environ, reason="requires saved wide-lens trials")
def test_wide_preview():
    out = Path(os.environ["WRIST_WIDE"])
    w = OmegaConf.load(out.parent/"config.yaml")
    with np.load(out/"trained.npz") as archive:
        q, half = archive["q"], archive["half"]
    columns = [
        ("matched", "Sim optics", "90° square"),
        ("wide", "2 MP  ·  full", "125° horizontal"),
        ("crop", "2 MP  ·  crop", "Center square"),
        ("five", "5 MP  ·  full", "86° horizontal"),
        ("five_crop", "5 MP  ·  crop", "Center square"),
    ]
    data = {}
    for key, _, _ in columns:
        with np.load(out/f"{key}.npz") as archive:
            data[key] = {name: archive[name] for name in ("rgb", "area", "distance", "far")}
    wide = data["wide"]
    dist = wide["distance"]
    far = np.flatnonzero(wide["far"])
    rows = [np.argsort(dist)[len(dist)//2], far[np.argsort(wide["area"][far])[len(far)//2]],
            dist.argmax()]
    assert len(set(rows)) == 3
    model = wrist_scene(w).compile()
    state = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.19, 0, .13]
    cam.distance, cam.elevation, cam.azimuth = .62, -23, 112
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
    opt.sitegroup[:] = 0
    size, gutter = 224, 16
    pitch = size+gutter
    canvas = Image.new("RGB", (pitch*(1+len(columns))+gutter, 1010), "#101922")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, px, color="#eaf3fa", bold=False):
        face = "Bold" if bold else "Regular"
        font = ImageFont.truetype(f"LiberationSans-{face}.ttf", px)
        draw.text((x, y), text, font=font, fill=color)

    accent = "#76e5cf"
    label(gutter, 14, "Sponge visibility at 32 × 32", 32, bold=True)
    label(gutter, 58, "Same pose across each row   /   Estimated lens projections   /   Full frames keep their aspect ratio", 20, "#b2c5d6")
    for j, (_, name, detail) in enumerate([("", "Arm pose", "Lens to sponge center"), *columns]):
        x = gutter+j*pitch
        color = accent if j in (2, 3) else "#ffce95" if j in (4, 5) else "#ffffff"
        label(x, 104, name, 23, color, True)
        label(x, 133, detail, 18, "#b2c5d6")
    with mujoco.Renderer(model, height=size, width=size) as renderer:
        for i, index in enumerate(rows):
            y = 164+i*268
            resize_sponge(model, w, half[index])
            state.qpos[:] = q[index]
            mujoco.mj_forward(model, state)
            renderer.update_scene(state, camera=cam, scene_option=opt)
            canvas.paste(Image.fromarray(renderer.render()), (gutter, y))
            label(gutter, y+size+5, f"{dist[index]*100:.1f} cm", 21, accent, True)
            for j, (key, _, _) in enumerate(columns, 1):
                x = gutter+j*pitch
                frame = Image.fromarray(data[key]["rgb"][index])
                assert frame.size == (w.size, w.size)
                canvas.paste(frame.resize((size, size), Image.Resampling.NEAREST), (x, y))
                area = data[key]["area"][index]
                label(x, y+size+5, f"{area:.1f} px" if area else "Out of view",
                      20, "#eaf3fa" if area else "#ffb382")
            print("row", index, dist[index], [data[k]["area"][index] for k, _, _ in columns])
    label(gutter, 970, "Pixel counts measure visible sponge area. Each output pixel averages nine rays. The arm view shows the pose.", 18, "#b2c5d6")
    canvas.save(out/"framing.png")
