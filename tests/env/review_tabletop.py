"""Render CPU MuJoCo overviews and actual Warp wrist rasters without CUDA.

Run python -m pytest -qs tests/env/review_tabletop.py with an OpenGL backend
and the pinned BGE-small encoder or its cached vectors. The standalone HTML
and individual renders go in outputs/tabletop/catalog/.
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
from src.sim.scene import lift_scene
from src.workbench.layouts import Layout, candidates
from src.workbench.reachability import Replay
from src.workbench.world import TRAYS, _geom_name, half_size, visible_geoms


@pytest.mark.parametrize("recipe,native", [("interactions_dense", False), ("tabletop", False), ("tabletop", True)])
def test_visible_starts(recipe, native):
    with wp.ScopedDevice("cpu"):
        render(recipe, native)


def render(recipe, native):
    overrides = ["recipe="+recipe]
    if native:
        # A quarter of the sensor pixels for the same projected area.
        overrides.extend(["lift.size=32", "lift.input_mode=native", "lift.workspace.min_pixels=4"])
    w = config(overrides).lift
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
    if native:
        out = out/"native32"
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
            groups = [visible_geoms(model, name) for name, active in
                      zip(subjects, layout.active, strict=True) if active]
            pixels = torch.stack([sum((ids == g).sum(1) for g in group)
                                  for group in groups], 1).amin(1)
            visible = (pixels >= w.workspace.min_pixels).sum().item()
            # Prefer complete silhouettes for the gallery. The production
            # reset only requires a minimum number of visible pixels.
            square = ids.reshape(n, w.size, w.size)
            edge = torch.cat([square[:, 0], square[:, -1], square[:, :, 0], square[:, :, -1]], 1)
            clipped = torch.isin(edge, torch.tensor([g for group in groups for g in group])).any(1)
            print(recipe, w.size, i, visible, "of", n)
            assert visible > 0
            index = pixels.masked_fill(clipped, -1).argmax().item()
            assert pixels[index] >= w.workspace.min_pixels and not clipped[index]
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


def test_catalog_views():
    """Save full scenes, individual pinches and native policy-resolution images."""
    from src.workbench.viewer import scene_options
    from tests.env.test_tabletop_catalog import STACKS, catalog, pickup, settle_stack

    cfg, m = catalog()
    out = Path("outputs/tabletop/catalog")
    out.mkdir(parents=True, exist_ok=True)
    for tray in TRAYS:
        m.geom_rgba[m.geom_bodyid == m.body(tray).id, :3] = list(cfg.lift.sort.tray_rgb)
    opt = scene_options()
    cam = mujoco.MjvCamera()
    m.vis.global_.offwidth, m.vis.global_.offheight = 900, 600
    # Keep shadow resolution and depth precision local to the desk despite
    # the off-table free bodies. This affects only the overview renderer.
    m.stat.center[:] = [.22, 0, .10]
    m.stat.extent = 1.
    m.vis.map.znear = .003
    m.vis.map.shadowclip = .48
    bank = tuple(candidates(m, TABLETOP))
    with wp.ScopedDevice("cpu"), mujoco.Renderer(m, 600, 900) as renderer:
        def save(d, key, at, distance, elevation, azimuth, *, isolate=()):
            cam.lookat[:] = at
            cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
            renderer.update_scene(d, camera=cam, scene_option=opt)
            if isolate:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                    if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid not in (*isolate, m.geom("floor").id):
                        geom.rgba[3] = 0
            Image.fromarray(renderer.render()).save(out/f"{key}.png")

        for i, desk in enumerate(bank):
            d = Replay(m, desk, TABLETOP, opened=True, high=True).data
            save(d, f"desk-{i}", [.234, 0., .055], .636, -57, 156)
        for i, names in enumerate(STACKS):
            d = settle_stack(m, names)
            save(d, f"stack-{i}", [.21, 0., .045], .20, -19, 115)
        states = []
        for i, name in enumerate(TABLETOP):
            desk = next(d for d in bank if d.active[i])
            r = Replay(m, desk, TABLETOP, opened=True, high=True)
            body = m.geom(_geom_name(name)).bodyid[0]
            at = r.data.xpos[body].copy()
            yaw = np.degrees(np.arctan2(r.data.xmat[body, 3], r.data.xmat[body, 0]))
            save(r.data, name, at, .105, -34, yaw+115, isolate=visible_geoms(m, name))
            r.go(*at[:2], .074, .58, .12)
            states.append(r.data)
            d = pickup(m, name).data
            save(d, f"{name}-arm", [.225, 0., .115], .68, -31, 113)
            # View the charger from its plug end so both blades are visible.
            angle = yaw+145 if name == "charger" else yaw-19
            save(d, f"{name}-grip", d.xpos[body] + [0, 0, .014], .145, -12, angle)
        for size in (32, 64):
            wrist_sheet(m, states, out, size, cfg.lift.workspace.min_pixels)
        # Replay a single closure and release. Show its slide displacement
        # with the free pose aligned for a direct comparison of widths.
        d = pickup(m, "carton").data
        joint = d.joint("carton_crush")
        held = joint.qpos[0]
        d.ctrl[-1] = .72
        mujoco.mj_step(m, d, 20)
        widths = []
        carton = mujoco.MjData(m)
        parts = visible_geoms(m, "carton")
        for i, shift in enumerate((0., held, joint.qpos[0])):
            carton.joint("carton_joint").qpos[:3] = [.21, 0., half_size(m, "carton")[2]]
            carton.joint("carton_crush").qpos[0] = shift
            mujoco.mj_forward(m, carton)
            save(carton, f"compression-{i}", [.21, 0., .014], .115, -90, 90, isolate=parts)
            widths.append(round(1000*(2*half_size(m, "carton")[1]-shift), 2))
        gallery(m, out, bank, STACKS, widths)


def wrist_sheet(m, states, out, size, min_pixels):
    """Render at the native raster size before nearest-neighbor enlargement."""
    n = len(states)
    model = mjw.put_model(m)
    data = mjw.make_data(m, nworld=n, nconmax=48, njmax=768)
    wp.to_torch(data.qpos)[:] = torch.tensor(np.stack([d.qpos for d in states]))
    wp.to_torch(data.mocap_pos)[:] = torch.tensor(np.stack([d.mocap_pos for d in states]))
    rc = mjw.create_render_context(m, n, cam_active=["wrist"], cam_res=(size, size),
                                   render_rgb=True, render_seg=True, enabled_geom_groups=[0, 2])
    image = wp.empty((n, size, size), dtype=wp.vec3)
    mjw.fwd_kinematics(model, data)
    mjw.refit_bvh(model, data, rc)
    mjw.render(model, data, rc)
    mjw.get_rgb(rc, 0, image)
    ids = rc.seg_data.numpy()[..., 0].reshape(n, size, size)
    rgb = (image.numpy()*255).round().clip(0, 255).astype("uint8")
    sheet = Image.new("RGB", (3*size, 2*size))
    colors = []
    for i, name in enumerate(TABLETOP):
        mask = np.isin(ids[i], visible_geoms(m, name))
        assert mask.sum() >= min_pixels
        assert not (mask[[0, -1]].any() or mask[:, [0, -1]].any())
        colors.append(np.median(rgb[i][mask], axis=0))
        print(name, size, mask.sum(), colors[-1])
        frame = Image.fromarray(rgb[i])
        frame.save(out/f"{name}-{size}.png")
        sheet.paste(frame, (i%3*size, i//3*size))
    # Compare median 8-bit RGB under the same fixed lighting. Each
    # visible fixture part gets its own sample.
    fixtures = []
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name in (*TRAYS, "cabinet", "drawer", "switch", "toggle"):
            pixels = rgb[ids == i]
            if len(pixels) >= 4:
                fixtures.append(np.median(pixels, axis=0))
    colors = np.array(colors)
    distances = np.linalg.norm(colors[:, None] - colors, axis=2)
    between = distances[np.triu_indices(n, 1)].min()
    fixture_gap = np.linalg.norm(colors[:, None] - fixtures, axis=2).min()
    print(size, "minimum RGB distance between objects / to fixtures", between, fixture_gap)
    # The unchanged dark sponge is closest to a shadowed tray wall.
    assert between > 100 and fixture_gap > 60
    sheet.resize((960, 640), Image.Resampling.NEAREST).save(out/f"wrist-{size}.png")


def gallery(m, out, bank, stacks, widths):
    """Bundle only this render pass, so the report is portable and self-contained."""
    import base64
    import json
    from src.policy.instruction import NOUNS

    def image(key):
        return "data:image/png;base64," + base64.b64encode((out/f"{key}.png").read_bytes()).decode()

    items = []
    for name in TABLETOP:
        geom = m.geom(_geom_name(name))
        items.append(dict(name=NOUNS.get(name, name), dimensions=(half_size(m, name)*2000).round(1).tolist(),
                          grams=round(m.body_subtreemass[geom.bodyid[0]]*1000),
                          images=[image(name+suffix) for suffix in ("", "-grip", "-arm", "-32", "-64")]))
    desks = [dict(image=image(f"desk-{i}"), names=[item["name"] for item, visible in
                   zip(items, layout.active, strict=True) if visible]) for i, layout in enumerate(bank)]
    towers = [dict(image=image(f"stack-{i}"), names=[NOUNS.get(n, n) for n in names])
              for i, names in enumerate(stacks)]
    data = dict(items=items, desks=desks, stacks=towers, wrists=[image(f"wrist-{s}") for s in (32, 64)],
                compression=[dict(image=image(f"compression-{i}"), width=w) for i, w in enumerate(widths)])
    template = Path(__file__).with_name("tabletop_catalog.html").read_text()
    (out/"index.html").write_text(template.replace("/*CATALOG*/", json.dumps(data)))


def test_noun_separation():
    """Check the pinned encoder on unseen wording within each verb/side."""
    from src.policy.instruction import NOUNS, embed_phrases, phrasings
    from src.workbench.world import Goal

    nouns = embed_phrases([NOUNS.get(n, n) for n in TABLETOP], "bge_small")
    print("Noun cosine similarities", nouns @ nouns.T)
    for verb, side in (("touch", None), ("hold", None), ("inside", "left"), ("inside", "right")):
        texts = [t for n in TABLETOP for t in phrasings(Goal(verb, n, side))]
        vectors = embed_phrases(texts, "bge_small").view(len(TABLETOP), 12, -1)
        centers = torch.nn.functional.normalize(vectors[:, :10].mean(1))
        scores = vectors[:, 10:] @ centers.T
        print(verb, side, "minimum margin", -scores.topk(2).values.diff(dim=2).max().item())
        assert (scores.argmax(2) == torch.arange(len(TABLETOP))[:, None]).all()
