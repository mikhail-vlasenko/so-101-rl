"""Frozen RGB benchmark on matched workspace starts. Run in the Warp overlay.

WRIST_RUN=outputs/wrist/lift-force python -m pytest -sv tests/env/review_lift_vision.py

Draw starts with the training camera. Move the lens only after rejection
sampling so even newly invisible targets count. Render-time segmentation
and depth provide paint coordinates and visibility diagnostics only.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path

import mujoco
from mujoco_warp._src.math import mul_quat, quat_to_mat
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
import torch
import warp as wp

from src.evaluation.metrics import report
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy, policy_rgb
from src.policy.settings import config
from src.sim.desk import enabled
from src.sim.env import setup, LiftEnv
from src.sim.scene import JAW_MATERIALS, mounted, lift_scene

CLUTTER = ("notes and rings", "boxes and cups", "busy oak")


@dataclass(frozen=True)
class View:
    white: bool = False
    foam: tuple[float, float, float] | None = None
    scrub: bool = False
    scrub_rgb: tuple[float, float, float] | None = None
    table: tuple[float, float, float] | None = None
    grain: bool = False
    light: tuple[float, float, float] | None = None
    mount: bool = False
    fovy: int | None = None
    blur: bool = False
    clutter: int | None = None
    objects: bool = False
    fisheye: bool = True


def views(w):
    white = View(white=True)
    pale = View(foam=(.84, .76, .46))
    two_tone = replace(pale, scrub=True)
    tan = (.58, .34, .18)
    combined = replace(two_tone, white=True, table=tan, grain=True)
    cases = {
        "trained": View(),
        "white jaws": white,
        "white warm": replace(white, light=(1.15, .84, .6)),
        "white cool": replace(white, light=(.65, .86, 1.10)),
        "pale foam": pale,
        "cream foam": View(foam=(.94, .88, .66)),
        "green scrub": two_tone,
        "dark grey": View(table=(.12, .12, .12)),
        "light grey": View(table=(.64, .64, .64)),
        "plain tan": View(table=tan),
        "tan grain": View(table=tan, grain=True),
        "soft focus": View(blur=True),
        "combined": combined,
    }
    for fovy in (61, 75, 90, 110):
        if enabled(w):
            cases[f"crop {fovy} deg"] = View(fovy=fovy)
        else:
            cases[f"mount {fovy}"] = View(mount=True, fovy=fovy)
    cases["combined mount"] = replace(combined, mount=True, fovy=90)
    if mounted(w):
        # These changes are already present in the new physical scene.
        for key in ("white jaws", "pale foam", "green scrub", "combined", "combined mount"):
            del cases[key]
        cases.pop(f"mount {w.fovy:g}", None)
        cases["blue scrub"] = View(scrub_rgb=(.09, .25, .48))
        cases["yellow foam"] = View(foam=(.95, .85, .25))
    if enabled(w):
        cases["clear board"] = View(clutter=0)
        cases["keyboard"] = View(clutter=1)
        cases["notes and rings"] = View(clutter=2)
        cases["cyan notes"] = View(clutter=3)
        cases["boxes and cups"] = View(clutter=0, objects=True)
        cases["busy warm desk"] = View(clutter=1, foam=(.93, .84, .57),
                                       light=(1.15, .84, .6), fovy=78)
        cases["busy oak"] = View(clutter=2, table=tan, grain=True)
        cases["pinhole 94"] = View(fovy=94, fisheye=False)
    return cases


@wp.kernel
def _remount(cam: int, rotation: wp.quat, quat: wp.array2d[wp.quat]):
    i = wp.tid()
    quat[i, cam] = mul_quat(rotation, quat[i, cam])


@wp.kernel
def _paint(rgb: wp.array3d[wp.vec3], ids: wp.array2d[wp.vec2i], depth: wp.array2d[float],
           cam_pos: wp.array2d[wp.vec3], cam_mat: wp.array2d[wp.mat33],
           pos: wp.array2d[wp.vec3], quat: wp.array2d[wp.quat], size: wp.array2d[wp.vec3],
           cam: int, sponge: int, floor: int, tangent: float):
    i, y, x = wp.tid()
    side = rgb.shape[1]
    p = y*side+x
    geom = ids[i, p][0]
    if geom != sponge and geom != floor:
        return
    scale = tangent/float(side)
    ray = wp.vec3(float(2*x+1-side)*scale, float(side-2*y-1)*scale, -1.0)
    hit = cam_pos[i, cam] + (cam_mat[i, cam] @ ray)*depth[i, p]
    if geom == sponge:
        local = wp.transpose(quat_to_mat(quat[i, sponge])) @ (hit-pos[i, sponge])
        # The scrub layer covers the last fifth of local Z, including the side band.
        if local[2] > 0.6*size[i, sponge][2]:
            rgb[i, y, x] = wp.cw_mul(rgb[i, y, x], wp.vec3(0.15, 0.48, 0.38))
    else:
        grain = 0.93 + 0.07*wp.sin(480.0*hit[1] + 1.8*wp.sin(23.0*hit[0]))
        rgb[i, y, x] = rgb[i, y, x]*grain


def _peripherals(scene):
    # Keep visual-only objects below the floor until the matched start is drawn.
    # Opposite sides of the work area get cups, stacked books and small boxes.
    props = [
        (.14, .16, .055, .034, .034, .055, (.82, .33, .19), True),
        (.27, -.17, .049, .035, .035, .049, (.11, .38, .52), True),
        (.24, .20, .012, .060, .055, .012, (.08, .11, .18), False),
        (.25, .20, .031, .060, .055, .007, (.9, .88, .78), False),
        (.24, .20, .044, .058, .053, .006, (.32, .55, .28), False),
        (.12, -.18, .026, .056, .04, .026, (.87, .78, .42), False),
        (.39, .00, .045, .045, .076, .045, (.24, .23, .21), False),
    ]
    heights = []
    for i, (x, y, z, dx, dy, dz, color, round_side) in enumerate(props):
        kind = mujoco.mjtGeom.mjGEOM_CYLINDER if round_side else mujoco.mjtGeom.mjGEOM_BOX
        size = [dx, dz, 0] if round_side else [dx, dy, dz]
        scene.worldbody.add_geom(name=f"prop_{i}", type=kind, size=size, pos=[x, y, -1.],
                                 group=2, contype=0, conaffinity=0, rgba=[*color, 1])
        heights.append(z)
    return heights


class Trials(LiftEnv):
    view = None

    def __init__(self, cfg):
        scene = lift_scene(cfg.lift)
        heights = _peripherals(scene) if enabled(cfg.lift) else []
        super().__init__(cfg, evaluation=True, render_depth=not enabled(cfg.lift), scene=scene)
        self.props = [self.model.geom(f"prop_{i}").id for i in range(len(heights))]
        self.heights = self.q.new_tensor(heights)
        assert self.workspace and self.latency and self.noise_model
        self.cam = self.model.camera("wrist").id
        self.rays = wp.to_torch(self.rc.ray).clone()
        self.colors = wp.to_torch(self.m.mat_rgba).clone()
        self.lamp = wp.to_torch(self.m.light_diffuse).clone()
        self.textures = wp.to_torch(self.m.mat_texid).clone()
        self.jaws = [self.model.material(name).id for name in JAW_MATERIALS]
        self.planned = cfg.lift.mount if mounted(cfg.lift) else config().lift.mount
        self.table = self.model.material("groundplane").id

    def reset(self):
        if self.view is None:
            super().reset()
            return
        rays = wp.to_torch(self.rc.ray)
        rays.copy_(self.rays)
        if self.desk:
            wp.to_torch(self.d.geom_xpos)[:, self.props, 2] = -1.
        view = self.view
        self.view = None
        super().reset()
        self.view = view
        self.tangent = math.tan(math.radians(view.fovy or self.w.fovy)/2)
        if view.mount and not mounted(self.w):
            offset = np.subtract(self.planned.camera_pos, self.model.cam_pos[self.cam])
            wp.to_torch(self.m.cam_pos)[:, self.cam] += self.q.new_tensor(offset)
            inv = self.model.cam_quat[self.cam].copy()
            inv[1:] *= -1
            delta = np.empty(4)
            quat = np.array(self.planned.camera_quat)
            mujoco.mju_mulQuat(delta, quat/np.linalg.norm(quat), inv)
            wp.launch(_remount, self.n, inputs=[self.cam, wp.quat(*delta), self.m.cam_quat])
        if view.fovy and self.desk:
            self.desk.lens(math.radians(view.fovy)/2/self.desk.half_angle, view.fisheye)
        elif view.fovy:
            rays[:, :2] *= self.tangent/math.tan(math.radians(self.w.fovy)/2)
            rays.div_(rays.norm(dim=1, keepdim=True))

        colors = wp.to_torch(self.m.mat_rgba)
        colors[:, self.jaws] = self.colors[:, self.jaws]
        if not self.lighting:
            colors[:, self.table] = self.colors[:, self.table]
        textures = wp.to_torch(self.m.mat_texid)
        textures.copy_(self.textures)
        if view.white:
            colors[:, self.jaws, :3] = self.planned.white
        if self.desk:
            desk = self.desk.params
            # Warp caches world-body transforms separately in both Data buffers.
            for data in (self.d, self.latency.camera):
                wp.to_torch(data.geom_xpos)[:, self.props, 2] = self.heights if view.objects else -1.
            if view.table:
                desk[:, 2:5] = self.q.new_tensor(view.table)
                desk[:, 5] = 0
                desk[:, 6] = 0.21 if view.grain else 0
                desk[:, 7] = 0
            if view.clutter is not None:
                desk[:, 7] = float(view.clutter > 0)
                desk[:, 13] = view.clutter
                desk[:, 10:13:2] *= 0.86
                if not view.table:
                    desk[:, 5] = 1
        elif view.table:
            textures[:, self.table] = -1
            colors[:, self.table, :3] = self.q.new_tensor(view.table)
        foam = self.workspace.layers[0] if self.workspace.layers else self.obj
        rgba = wp.to_torch(self.m.geom_rgba)
        if view.foam or not self.desk:
            rgba[:, foam, :3] = self.q.new_tensor(view.foam or self.model.geom_rgba[foam, :3])
        if self.workspace.layers:
            scrub = self.workspace.layers[1]
            if view.scrub_rgb or not self.desk:
                rgba[:, scrub, :3] = self.q.new_tensor(view.scrub_rgb or self.model.geom_rgba[scrub, :3])
        lamp = wp.to_torch(self.m.light_diffuse)
        if not self.lighting:
            lamp.copy_(self.lamp)
        if view.light:
            lamp.mul_(self.q.new_tensor(view.light))
        self.rc.render_seg.fill_(True)
        self.render()
        self.capture_image()
        self.visible = self.workspace.visible_pixels(self)
        self.initial_rgb = self.rgb.clone()
        self.initial_state = self.observe()[0]

    def capture_image(self, *, allow_drop=False):
        view = self.view
        if view and not self.desk and (view.scrub or view.grain):
            # Use the exposure's pose, even when the arm has since moved.
            data = self.latency.camera if allow_drop else self.d
            wp.launch(_paint, self.image.shape, inputs=[
                self.image, self.rc.seg_data, self.rc.depth_data, data.cam_xpos, data.cam_xmat,
                data.geom_xpos, data.geom_xquat, self.m.geom_size, self.cam,
                self.obj if view.scrub else -2, self.floor if view.grain else -2, self.tangent])
        if view and view.blur:
            pixels = self.rendered.permute(0, 3, 1, 2)
            r = self.desk.scale if self.desk else 1
            pixels.copy_(torch.nn.functional.avg_pool2d(pixels, 2*r+1, 1, r, count_include_pad=False))
        super().capture_image(allow_drop=allow_drop)


def _reset(env, view):
    seed = env.w.eval_seed
    setup(seed)
    env.noise_model.generator.manual_seed(seed)
    env.latency.seed(seed)
    env.view = view
    env.reset()
    return env.initial_rgb.clone()


@pytest.mark.parametrize("physical,desk", [("true", "true"), ("true", "false"), ("false", "false")])
def test_matched_vision(physical, desk):
    cfg = config(["lift.worlds=64", "lift.latency.enabled=true", "lift.dr.scale=1",
                  "lift.mount.enabled="+physical, "lift.checker.enabled="+physical,
                  "lift.hiwonder.enabled="+desk])
    env = Trials(cfg)
    base = _reset(env, View())
    q, half = env.q.clone(), env.half.clone()
    pixels = env.visible.clone()
    nominal = wp.to_torch(env.d.cam_xmat)[:, env.cam].clone()
    assert (pixels >= cfg.lift.workspace.min_pixels).all()
    for name, view in views(env.w).items():
        rgb = _reset(env, view)
        torch.testing.assert_close(env.q, q, atol=0, rtol=0)
        torch.testing.assert_close(env.half, half, atol=0, rtol=0)
        assert torch.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1
        if view.objects:
            assert (env.visible <= pixels).all()
            assert not torch.equal(rgb, clean)
        elif not view.mount and not view.fovy:
            assert torch.equal(env.visible, pixels)
        else:
            target = np.empty(9)
            quat = np.array(env.planned.camera_quat)
            mujoco.mju_quat2Mat(target, quat/np.linalg.norm(quat))
            source = np.empty(9)
            mujoco.mju_quat2Mat(source, env.model.cam_quat[env.cam])
            hand = np.empty(9)
            mujoco.mju_quat2Mat(hand, wp.to_torch(env.d.xquat)[0, env.gripper_id].double().cpu().numpy())
            hand = hand.reshape(3, 3)
            jitter = source.reshape(3, 3).T @ hand.T @ nominal[0].cpu().numpy()
            expected = hand @ target.reshape(3, 3) @ jitter
            np.testing.assert_allclose(wp.to_torch(env.d.cam_xmat)[0, env.cam].cpu().numpy(),
                                       expected, atol=1e-5)
        if name != "trained":
            assert not torch.equal(rgb, base), name
        if name == "clear board":
            clean = rgb
        if name == "pale foam":
            pale = rgb
        if name == "green scrub":
            changed = (rgb != pale).any(3).flatten(1)
            assert changed.any()
            assert not (changed & (env.workspace.seg[:, :, 0] != env.obj)).any()
        env.step(torch.zeros_like(env.actions))
        env.check()
    assert torch.equal(_reset(env, View()), base)


def _preview(dest, previews, summary=None):
    side, top = (64, 106) if summary else (96, 0)
    width = 1152 if summary else 960
    sheet = Image.new("RGB", (width, top+(side+4)*len(previews)), "#121b25")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    columns = (("short", "By 3.2 s"), ("success", "By 20 s"), ("final", "Held at end"))
    if summary:
        draw.text((12, 12), "SO-101    /    HiWonder 2 MP    /    Simulated lift",
                  font=ImageFont.load_default(size=26), fill="white")
        draw.text((12, 49), f"{summary['n']} matched starts per row, recovery enabled. "
                  "A lift needs 0.4 s of loaded contact at 100 mm or higher.", font=font, fill="#acc0d1")
        draw.text((12, 78), "Condition", font=font, fill="#acc0d1")
        draw.text((192, 78), "First eight wrist frames", font=font, fill="#acc0d1")
        for col, (_, title) in enumerate(columns):
            draw.text((725+col*144, 78), title, font=font, fill="#acc0d1")
    for i, (name, images) in enumerate(previews.items()):
        y = top+i*(side+4)
        draw.text((12, y+side//2-11), name, fill="white", font=font)
        for j, frame in enumerate(images):
            tile = Image.fromarray(frame).resize((side, side), Image.Resampling.NEAREST)
            sheet.paste(tile, (192+side*j, y))
        if summary:
            for col, (metric, _) in enumerate(columns):
                x = 725+col*144
                value = summary["scores"][name][metric]
                color = "#66e2be" if metric == "success" else "#a5c1dc"
                draw.text((x, y+11), f"{value:.1%}", font=font, fill=color)
                draw.rectangle((x, y+40, x+117, y+45), fill="#2c3b4e")
                if value:
                    draw.rectangle((x, y+40, x+round(117*value), y+45), fill=color)
    sheet.save(dest/"views.png")


@pytest.mark.skipif("WRIST_COMPARE" not in os.environ, reason="requires compatible RGB policies")
@torch.no_grad()
def test_desk_comparison():
    """Run several policies on identical initial images at the target camera."""
    run = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(run)
    w = cfg.lift
    assert enabled(w)
    w.eval_seed = int(os.environ["WRIST_VISION_SEED"])
    w.worlds = int(os.environ["WRIST_VISION_WORLDS"])
    lift = os.environ.get("WRIST_COMPARE_LIFT", "recovery")
    assert lift in ("policy", "recovery")
    prefix = "compare" if lift == "recovery" else "compare_policy"
    dest = run/f"{prefix}_{w.eval_seed}_{w.worlds}"
    dest.mkdir(exist_ok=True)
    setup(w.eval_seed)
    env = Trials(cfg)
    net = policy(env).eval()
    cases = views(w)
    scores = {}
    previews = {name: (_reset(env, view)[:8]*255).round().byte().cpu().numpy()
                for name, view in cases.items()}
    _preview(dest, previews)
    reference = {}
    for path in os.environ["WRIST_COMPARE"].split(","):
        net.load_state_dict(torch.load(path, weights_only=True))
        scores[path] = {}
        for name in os.environ["WRIST_CASES"].split(","):
            env.view = cases[name]
            result = rollout(env, net, "live", False, lift=lift)
            inputs = (result["initial"], result["half"], env.initial_rgb.cpu().numpy())
            if name in reference:
                for a, b in zip(inputs, reference[name], strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                reference[name] = inputs
            row = report(result, slice(None))
            scores[path][name] = row
            print(path, name, row["short"], row["success"], row["final"], flush=True)
            (dest/"metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False)+"\n")


def _input_hash(data, env):
    """Compare starts across processes without retaining all floating point RGB."""
    digest = hashlib.sha256()
    for array in (data["initial"], data["half"], env.initial_state.cpu().numpy(), env.initial_rgb.cpu().numpy()):
        digest.update(array.tobytes())
    return digest.hexdigest()


@pytest.mark.skipif("WRIST_RUN" not in os.environ, reason="Set WRIST_RUN to a delayed RGB run")
@torch.no_grad()
def test_vision_benchmark():
    run = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(run)
    w = cfg.lift
    if "WRIST_VISION_WORLDS" in os.environ:
        w.worlds = int(os.environ["WRIST_VISION_WORLDS"])
    assert w.worlds >= 8 and w.latency.enabled and w.dr.scale > 0
    seed = int(os.environ.get("WRIST_VISION_SEED", "83893"))
    assert seed not in (w.seed, w.eval_seed)
    w.eval_seed = seed
    dest = run/f"vision_{seed}"
    if "WRIST_VISION_WORLDS" in os.environ:
        dest = run/f"{dest.name}_{w.worlds}"
    dest.mkdir(exist_ok=True)
    setup(seed)
    env = Trials(cfg)
    net = policy(env).eval()
    net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
    scores, previews, outcomes, inputs = {}, {}, {}, {}
    for name, view in views(w).items():
        env.view = view
        data = rollout(env, net, "live", False, lift="recovery")
        actions = net.mean(env.initial_rgb, env.initial_state)
        if name == "trained":
            ref_q, ref_half, ref_actions = data["initial"], data["half"], actions
            ref_state = env.initial_state
        np.testing.assert_array_equal(ref_q, data["initial"])
        np.testing.assert_array_equal(ref_half, data["half"])
        torch.testing.assert_close(env.initial_state, ref_state, atol=0, rtol=0)
        inputs[name] = _input_hash(data, env)
        visible = env.visible.cpu().numpy() >= w.workspace.min_pixels
        delta = (actions-ref_actions).square().mean(1).sqrt().cpu().numpy()
        assert np.isfinite(delta).all()
        scores[name] = dict(report(data, slice(None)), visible=float(visible.mean()),
                            action_rms=float(delta.mean()), successes=int(data["success"].sum()))
        outcomes[name] = data["success"]
        previews[name] = (policy_rgb(env.initial_rgb[:8], w.input_mode)*255).round().byte().cpu().numpy()
        trials = {key: value for key, value in data.items() if value.ndim == 1}
        np.savez(dest/(name.replace(" ", "_")+".npz"), **trials,
                 visible_pixels=env.visible.cpu().numpy(), action_rms=delta)
        print(name, {k: round(scores[name][k], 4) for k in
                     ("visible", "action_rms", "short", "success", "floor")}, flush=True)
    summary = dict(seed=seed, n=env.n, checkpoint="final.pt", scores=scores, inputs=inputs)
    _preview(dest, previews, summary)
    if env.desk:
        pairs = {}
        for baseline, change in (("clear board", "keyboard"), ("clear board", "boxes and cups"),
                                 ("clear board", "notes and rings"), ("cyan notes", "notes and rings"),
                                 ("tan grain", "busy oak")):
            diff = outcomes[change].astype(float)-outcomes[baseline]
            pairs[f"{baseline} to {change}"] = dict(
                gained=int((diff == 1).sum()), lost=int((diff == -1).sum()),
                delta=float(diff.mean()), paired_se=float(diff.std(ddof=1)/math.sqrt(env.n)))
        summary["paired"] = pairs
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


@pytest.mark.skipif("WRIST_GRU_RUN" not in os.environ, reason="requires a finished GRU benchmark")
@torch.no_grad()
def test_clutter_memory():
    """Disable the learned history only, preserving the motor recovery timers."""
    run = Path(os.environ["WRIST_GRU_RUN"])
    cfg = saved_config(run)
    w = cfg.lift
    assert w.memory == "gru"
    w.eval_seed = int(os.environ["WRIST_VISION_SEED"])
    w.worlds = int(os.environ["WRIST_VISION_WORLDS"])
    dest = run/f"vision_{w.eval_seed}_{w.worlds}"
    reference = json.loads((dest/"metrics.json").read_text())
    setup(w.eval_seed)
    env = Trials(cfg)
    net = policy(env).eval()
    net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
    for name in CLUTTER:
        env.view = views(w)[name]
        data = rollout(env, net, "live", False, lift="recovery", reset_memory=True)
        assert _input_hash(data, env) == reference["inputs"][name]
        np.savez(dest/("reset_"+name.replace(" ", "_")+".npz"), success=data["success"])
        print(name, "without history", data["success"].mean(), flush=True)
