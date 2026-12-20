"""Render held-out trajectories offline. Only the bottom RGB feeds the policy."""
import json
from pathlib import Path
import subprocess
import argparse

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from omegaconf import OmegaConf

from src.tasks import drawer, sponge_machine
from src.policy.checkpoint import policy_settings
from src.sim.scene import LAYERS, mounted, resize_sponge, lift_scene


def drawer_framing(z):
    """Anticipate high lifts without zooming on individual contact bounces."""
    raised = np.clip((z-.11)/.26, 0, 1)
    window = np.hanning(21)
    return np.convolve(np.pad(raised, len(window)//2, mode="edge"), window/window.sum(), mode="valid")


def render(folder):
    metrics = json.loads((folder/"metrics.json").read_text())
    w = policy_settings(OmegaConf.load(folder.parent/"config.yaml"))
    records = []
    machine = sponge_machine.enabled(w)
    single = drawer.enabled(w) or machine
    for name in (("live",) if single else ("live", "shift_live", "shift_frozen")):
        with np.load(folder/f"{name}.npz") as f:
            records.append(dict(f))
    ref = records[0]
    starts = ref["rgb"][0]
    grid = Image.new("RGB", (4*196, ((len(starts)+3)//4)*196), "#101922")
    for i, frame in enumerate(starts):
        tile = Image.fromarray(frame).resize((192, 192), Image.Resampling.NEAREST)
        grid.paste(tile, (196*(i%4)+2, 196*(i//4)+2))
    grid.save(folder/"starts.png")
    m = lift_scene(w).compile()
    data = mujoco.MjData(m)
    z_index = m.joint("cube_joint").qposadr[0]+2
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.21, 0, 0.102]
    cam.distance, cam.elevation, cam.azimuth = 0.356, -17, 107
    if w.start == "workspace":
        cam.distance = 0.55
    if drawer.enabled(w):
        slide = m.joint("drawer_slide").qposadr[0]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
    opt.sitegroup[:] = 0
    font = ImageFont.load_default(size=20)
    title = ImageFont.load_default(size=25)
    muted, ink, accent = "#a9bed1", "#f5f7fb", "#69e3bf"
    labels = ["Original   /   live", "Shift   /   live", "Shift   /   frozen"]
    overview = "Pose overview, simplified desk" if "hiwonder" in w and w.hiwonder.enabled else "Wrist lift"
    # Show the first eligible start in each direction without filtering by outcome.
    signs = ref["sign"][ref["rows"]]
    selected = [np.flatnonzero(signs == sign)[0] for sign in np.unique(signs)]
    horizon = len(ref["q"])
    stills = (0, horizon//2, horizon-1) if single else (0, metrics["shift_tick"], 10, w.horizon-1, horizon-1)
    speed, rate = ("real time", "15") if horizon > w.horizon else ("half speed", "15/2")
    width, height = (1024, 600) if single else (1152, 800)
    view_width, view_height = (640, 480) if single else (352, 352)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-framerate", rate, "-i", "-", "-c:v",
           "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(folder/"rollouts.mp4")]
    with mujoco.Renderer(m, height=view_height, width=view_width) as renderer, subprocess.Popen(
            cmd, stdin=subprocess.PIPE) as video:
        for index in selected:
            if "half" in ref:
                resize_sponge(m, w, ref["half"][index])
            if mounted(w):
                m.light_dir[0] = ref["light_dir"][index]
                m.light_diffuse[0] = ref["diffuse"][index]
                m.mat_rgba[m.material("groundplane").id, :3] = ref["table_rgb"][index]
            row = ref["rows"][index]
            if machine:
                cam.lookat[:] = [w.machine.center_x, 0, .10]
                cam.distance, cam.elevation, cam.azimuth = .62, -45, 180
            elif single:
                framing = drawer_framing(ref["q"][:, index, z_index])
            else:
                mm = 1000*metrics["shift_m"]*signs[index]
            for t in range(horizon):
                canvas = Image.new("RGB", (width, height), "#101922")
                draw = ImageDraw.Draw(canvas)
                if machine:
                    draw.text((24, 21), "SO-101    /    Sponge machine", ink, font=title)
                    draw.text((700, 24), f"Trial {row}     /     {t/15:.2f} s", muted, font=font)
                elif single:
                    u = framing[t]
                    cam.lookat[:] = [.22-.06*u, 0, .107+.128*u]
                    cam.distance, cam.elevation, cam.azimuth = .56+.34*u, -26+8*u, 59
                    draw.text((24, 21), "SO-101    /    Drawer retrieval", ink, font=title)
                    draw.text((700, 24), f"Trial {row}     /     {t/15:.2f} s", muted, font=font)
                else:
                    draw.text((16, 12), f"SO-101    /    {overview}     |     trial {row}", ink, font=title)
                    draw.text((735, 16), f"t = {t/15:.2f} s     |     {speed}     |     {mm:+.0f} mm", muted, font=font)
                for col, rec in enumerate(records):
                    x = col*384+16
                    q = rec["q"][t, index]
                    if machine:
                        for name in LAYERS:
                            m.geom(name).rgba[:3] = w.machine.colors[int(rec["color"][t, index])]
                    data.qpos[:] = q
                    mujoco.mj_forward(m, data)
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    scene = Image.fromarray(renderer.render())
                    rgb = Image.fromarray(rec["rgb"][t, index])
                    if single:
                        canvas.paste(scene, (24, 74))
                        canvas.paste(rgb.resize((288, 288), Image.Resampling.NEAREST), (700, 74))
                        draw.text((700, 375), f"Wrist RGB   /   {rgb.width} x {rgb.height}", muted, font=font)
                        if machine:
                            draw.text((700, 433), f"Stage    {metrics['lift']}", ink, font=title)
                            if 0 < rec["hold_time"][row] <= t/15:
                                outcome = "Success" if rec["success"][row] else "Wrong drawer"
                                draw.text((700, 526), outcome, accent, font=title)
                            continue
                        draw.text((700, 433), f"Opening    {1000*q[slide]:.0f} mm", ink, font=title)
                        draw.text((700, 472), f"Sponge height    {1000*q[z_index]:.0f} mm", ink, font=title)
                        if 0 < rec["hold_time"][row] <= t/15:
                            draw.text((700, 526), "Lift scored", accent, font=title)
                        continue
                    draw.text((x, 59), labels[col], accent if col == 1 else ink, font=title)
                    canvas.paste(scene, (x, 100))
                    draw.text((x, 461), f"Sponge center    {1000*q[z_index]:.0f} mm", ink, font=font)
                    if col and t == metrics["shift_tick"]:
                        draw.text((x+227, 461), "SHIFT", accent, font=font)
                    if "hold_time" in rec and 0 < rec["hold_time"][row] <= t/15:
                        draw.text((x+227, 461), "Lift scored", accent, font=font)
                    canvas.paste(rgb.resize((256, 256), Image.Resampling.NEAREST), (x+48, 499))
                    draw.text((x+48, 764), f"Policy input   /   {rgb.width} x {rgb.height}", muted, font=font)
                video.stdin.write(canvas.tobytes())
                if index == selected[0] and t in stills:
                    canvas.save(folder/f"frame{t}.png")
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    render(parser.parse_args().folder)
