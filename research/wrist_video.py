"""Render held-out trajectories offline. Only the bottom RGB feeds the policy."""
import json
from pathlib import Path
import subprocess
import argparse

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from omegaconf import OmegaConf


def render(folder):
    metrics = json.loads((folder/"metrics.json").read_text())
    w = OmegaConf.load(folder.parent/"config.yaml")
    records = []
    for name in ("live", "shift_live", "shift_frozen"):
        with np.load(folder/f"{name}.npz") as f:
            records.append(dict(f))
    ref = records[0]
    m = mujoco.MjModel.from_xml_path("so101/scene_lift.xml")
    data = mujoco.MjData(m)
    z_index = m.joint("cube_joint").qposadr[0]+2
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.21, 0, 0.102]
    cam.distance, cam.elevation, cam.azimuth = 0.356, -17, 107
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    opt.sitegroup[:] = 0
    font = ImageFont.load_default(size=20)
    title = ImageFont.load_default(size=25)
    muted, ink, accent = "#a9bed1", "#f5f7fb", "#69e3bf"
    labels = ["Original   /   live", "Shift   /   live", "Shift   /   frozen"]
    # Show the first eligible start in each direction without filtering by outcome.
    signs = ref["sign"][ref["rows"]]
    selected = [np.flatnonzero(signs == sign)[0] for sign in np.unique(signs)]
    width, height = 1152, 800
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-framerate", "15/2", "-i", "-", "-c:v",
           "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(folder/"rollouts.mp4")]
    with mujoco.Renderer(m, height=352, width=352) as renderer, subprocess.Popen(
            cmd, stdin=subprocess.PIPE) as video:
        for index in selected:
            row = ref["rows"][index]
            mm = 1000*metrics["shift_m"]*signs[index]
            for t in range(w.horizon):
                canvas = Image.new("RGB", (width, height), "#101922")
                draw = ImageDraw.Draw(canvas)
                draw.text((16, 12), f"SO-101    /    Wrist lift     |     trial {row}", ink, font=title)
                draw.text((735, 16), f"t = {t/15:.2f} s     |     half speed     |     {mm:+.0f} mm", muted, font=font)
                for col, rec in enumerate(records):
                    x = col*384+16
                    draw.text((x, 59), labels[col], accent if col == 1 else ink, font=title)
                    q = rec["q"][t, index]
                    data.qpos[:] = q
                    mujoco.mj_forward(m, data)
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    canvas.paste(Image.fromarray(renderer.render()), (x, 100))
                    draw.text((x, 461), f"Sponge center    {1000*q[z_index]:.0f} mm", ink, font=font)
                    if col and t == metrics["shift_tick"]:
                        draw.text((x+227, 461), "SHIFT", accent, font=font)
                    rgb = Image.fromarray(rec["rgb"][t, index])
                    canvas.paste(rgb.resize((256, 256), Image.Resampling.NEAREST), (x+48, 499))
                    draw.text((x+48, 764), "Policy input   /   32 x 32", muted, font=font)
                video.stdin.write(canvas.tobytes())
                if index == selected[0] and t in (0, metrics["shift_tick"], 10, w.horizon-1):
                    canvas.save(folder/f"frame{t}.png")
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    render(parser.parse_args().folder)
