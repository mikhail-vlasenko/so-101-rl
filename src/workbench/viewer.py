"""Render a portable gallery of actual MuJoCo resets. Cutaway is privileged."""
import base64
from io import BytesIO
import json
from pathlib import Path

import mujoco
from PIL import Image

from src.sim.scene import LAYERS
from .scoring import Monitor
from .world import generate


def _image(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def scene_options():
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
    return opt


def render(world, cfg):
    m, d = world.model, world.data
    opt = scene_options()
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.19, 0., .09]
    cam.distance, cam.elevation, cam.azimuth = .73, -36, 118
    # Limit the shadow map to the tabletop around the arm.
    m.vis.map.shadowclip = .42
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 660
    with mujoco.Renderer(m, height=660, width=960) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        overview = _image(r.render())
        cam.lookat[:] = [.226, 0., 0.]
        cam.distance, cam.elevation, cam.azimuth = .54, -90, 90
        cam.orthographic = 1
        # Hide arm and cabinet roof only in the diagnostic top view.
        r.update_scene(d, camera=cam, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        for g in r.scene.geoms[:r.scene.ngeom]:
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                geom = m.geom(g.objid)
                if (geom.group[0] in (2, 5) and geom.name not in LAYERS) or geom.name == "cabinet_top":
                    g.rgba[3] = 0.
        cutaway = _image(r.render())
    opt.geomgroup[5] = 0
    size = cfg.lift.size
    with mujoco.Renderer(m, height=size, width=size) as r:
        r.update_scene(d, camera="wrist", scene_option=opt)
        wrist = _image(r.render())
        r.enable_segmentation_rendering()
        seg = r.render()[:, :, 0]
        counts = {}
        for name in world.sources:
            ids = [m.geom(n).id for n in LAYERS] if name == "sponge" else [world.geom(name)]
            counts[name] = sum(int((seg == gid).sum()) for gid in ids)
    return dict(overview=overview, cutaway=cutaway, wrist=wrist, pixels=counts)


def record(world, cfg):
    goals = []
    cm = 100
    for g in world.goals:
        monitor = Monitor(world, g, cfg)
        goals.append(dict(label=str(g), code=g.encode(), relation=g.relation,
                          subject=g.subject, destination=g.destination, rewards=monitor.rewards,
                          seconds=round(monitor.required*world.model.opt.timestep, 3)))
    drawer = None
    if "drawer" in world.supports:
        drawer = "open" if world.data.joint("drawer_slide").qpos[0] else "closed"
    checks = dict(open=cfg.lift.drawer.open_m*cm, close=cfg.workbench.closed_m*cm,
                  hold=cfg.lift_env.target_height*cm, withdraw=cfg.lift.machine.withdraw*cm)
    return dict(checks=checks, seed=world.seed, layout=world.layout, sources=world.sources, drawer=drawer,
                goals=goals, **render(world, cfg))


def gallery(cfg, seed, count, layout, output):
    if count < 1:
        raise ValueError("Choose at least one scene")
    scenes = [record(generate(i, cfg, layout), cfg) for i in range(seed, seed+count)]
    template = Path(__file__).with_name("viewer.html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*SCENES*/", json.dumps(scenes)))
