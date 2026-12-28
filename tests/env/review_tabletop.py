"""Render CPU MuJoCo overviews and actual Warp wrist rasters without CUDA.

Run python -m pytest -qs tests/env/review_tabletop.py with an OpenGL backend.
The 128 poses are unconditional workspace samples before the in-view proposal.
"""
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image
import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")
import warp as wp

from src.control.servo_target import ServoTargetLimiter
from src.policy.instruction import SUBJECTS, TABLETOP
from src.policy.settings import config
from src.sim.reset import _arm_bank
from src.sim.scene import LAYERS, lift_scene
from src.workbench.layouts import Layout, candidates
from src.workbench.reachability import Replay
from src.workbench.world import TRAYS


@pytest.mark.parametrize("recipe", ["interactions_dense", "tabletop"])
def test_visible_starts(recipe):
    with wp.ScopedDevice("cpu"):
        render(recipe)


def render(recipe):
    w = config(["recipe="+recipe]).lift
    model = lift_scene(w).compile()
    for tray in TRAYS:
        model.geom_rgba[model.geom_bodyid == model.body(tray).id, :3] = list(w.sort.tray_rgb)
    if recipe == "tabletop":
        subjects = TABLETOP
        layouts = candidates(model, subjects)
    else:
        subjects = SUBJECTS
        x, offset = w.sort.object_x, w.sort.separation/2
        half = np.sqrt(.5)
        layouts = [Layout(((x+offset, 0., .0125, half, 0., 0., half),
                           (x-offset, 0., .014, half, 0., 0., half)), ())]

    n = w.bank_size = 128
    env = SimpleNamespace(model=model, w=w, q=torch.zeros(1),
                          drive=SimpleNamespace(limiter=ServoTargetLimiter(model, .1)),
                          ee_id=model.site("gripperframe").id,
                          cube_index=int(model.joint("cube_joint").qposadr[0]))
    poses, _ = _arm_bank(env, np.random.default_rng(241))
    m = mjw.put_model(model, batch_sizes={"geom_rgba": n})
    data = mjw.make_data(model, nworld=n, nconmax=48, njmax=768)
    rc = mjw.create_render_context(model, n, cam_active=["wrist"], cam_res=(w.size, w.size),
                                   render_rgb=True, render_seg=True, enabled_geom_groups=[0, 2])
    image = wp.empty((n, w.size, w.size), dtype=wp.vec3)
    ids = wp.to_torch(rc.seg_data)[..., 0]
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.226, 0, .05]
    cam.azimuth, cam.elevation, cam.distance = 90, -89.9, .67
    out = Path("outputs/tabletop")
    out.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, 480, 480) as overview:
        for i, layout in enumerate(layouts):
            replay = Replay(model, layout, subjects)
            d = replay.data
            q = wp.to_torch(data.qpos)
            q[:] = torch.as_tensor(d.qpos)
            q[:, replay.joints] = torch.tensor(poses, dtype=q.dtype)
            if model.nmocap:
                wp.to_torch(data.mocap_pos)[:] = torch.as_tensor(d.mocap_pos)
            mjw.fwd_kinematics(m, data)
            mjw.refit_bvh(m, data, rc)
            mjw.render(m, data, rc)
            mjw.get_rgb(rc, 0, image)
            groups = [LAYERS, *((name,) for name in subjects[1:])]
            pixels = torch.stack([sum((ids == model.geom(g).id).sum(1) for g in group)
                                  for group in groups], 1).amin(1)
            visible = (pixels >= w.workspace.min_pixels).sum().item()
            print(recipe, i, visible, "of", n)
            assert visible > 0
            index = pixels.argmax().item()
            d.qpos[replay.joints] = poses[index]
            mujoco.mj_forward(model, d)
            replay.check(None, None)
            overview.update_scene(d, camera=cam, scene_option=options)
            Image.fromarray(overview.render()).save(out/f"{recipe}-{i}-top.png")
            rgb = (image.numpy()[index]*255).clip(0, 255).astype("uint8")
            Image.fromarray(rgb).resize((320, 320), Image.Resampling.NEAREST).save(out/f"{recipe}-{i}-wrist.png")


def test_camera_clearance_sweep():
    """Correlated slot-corner stresses on the original and adjusted pair recipes."""
    from itertools import product
    from tests.env.test_tabletop_paths import layout, scene
    from src.workbench.reachability import Unreachable

    w = config(["recipe=interactions_dense"]).lift
    m = scene()
    for x, yaw in ((.218, .45), (w.sort.object_x, w.sort.yaw_jitter)):
        misses = []
        for dx, dy, angle, swap, name, side in product(
                (-.008, .008), (-.015, .015), (-yaw, yaw), (0, 1), SUBJECTS, (0, 1)):
            desk = layout(swap, x-.218+dx, dy, angle)
            try:
                replay = Replay(m, desk, SUBJECTS, opened=True, high=True)
                replay.place(name, side, hold=150)
            except Unreachable as error:
                misses.append((name, swap, dx, dy, angle, side, str(error)))
        print(x, yaw, "failed paths", len(misses), "of 64")
        if x == .218:
            assert misses and all("camera_contact" in miss[-1] for miss in misses)
        else:
            assert not misses, misses
