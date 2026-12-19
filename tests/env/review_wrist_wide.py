"""Compare plausible USB lenses at the same mounted wrist poses.

WRIST_RUN=outputs/wrist/lift-mounted-30g python -m pytest -sv tests/env/review_wrist_wide.py

Use the Warp overlay. Rejection sampling always uses the trained optics.
The vendor quotes horizontal angles but supplies no distortion calibration.
Equidistant and rectilinear rays explore sensitivity at the stated horizontal
angles. Only RGB and normal proprioception reach the frozen controller.
"""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from research.eval_wrist import rollout, saved_config
from research.train_wrist import policy, setup
from research.wrist import Wrist
from research.wrist_desk import project


@dataclass(frozen=True)
class Lens:
    name: str
    horizontal: float
    aspect: float
    crop: bool = False
    fisheye: bool = True

    def project(self, base, fovy):
        # Preserve Warp's tiled ray order. Both axes run from -1 to 1 at
        # sensor edges before converting to units of half the sensor width.
        uv = base[:, :2]/(-base[:, 2:]*math.tan(math.radians(fovy/2)))
        if self.crop:
            uv = uv / self.aspect
        return project(uv, math.radians(self.horizontal/2), self.fisheye)


def test_lens_axes():
    axes = torch.tensor([[0., 0., -1.], [1., 0., -1.], [0., 1., -1.]])
    for fish in (False, True):
        lens = Lens("edge", 125, 16/9, fisheye=fish)
        rays = lens.project(axes, 90)
        torch.testing.assert_close(rays.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(rays[0], axes[0])
        assert math.degrees(math.acos(-rays[1, 2]))*2 == pytest.approx(lens.horizontal)


class Wide(Wrist):
    lens = None
    samples = 3

    def __init__(self, cfg):
        super().__init__(cfg, evaluation=True)
        self.side = self.w.size*self.samples
        self.large = mjw.create_render_context(
            self.model, self.n, cam_active=["wrist"], cam_res=(self.side, self.side),
            render_rgb=True, render_seg=True, render_depth=False, enabled_geom_groups=[0, 2])
        self.base = wp.to_torch(self.large.ray).clone()
        self.pixels = wp.empty((self.n, self.side, self.side), dtype=wp.vec3)
        self.cam = self.model.camera("wrist").id

    def reset(self):
        if self.lens:
            rays = self.lens.project(self.base, self.w.fovy)
            wp.to_torch(self.large.ray).copy_(rays)
            rows = self.w.size if self.lens.crop else round(self.w.size/self.lens.aspect)
            self.border = (self.w.size - rows)//2*self.samples
            assert 2*self.border+rows*self.samples == self.side
        super().reset()

    def capture_image(self, *, allow_drop=False):
        if self.lens:
            d = self.latency.camera if allow_drop else self.d
            self.large.render_seg.fill_(not allow_drop)
            mjw.refit_bvh(self.m, d, self.large)
            mjw.render(self.m, d, self.large)
            mjw.get_rgb(self.large, 0, self.pixels)
            frame = wp.to_torch(self.pixels)
            b = self.border
            if b:
                frame[:, :b] = 0
                frame[:, -b:] = 0
            s, k = self.w.size, self.samples
            self.rendered.copy_(frame.view(self.n, s, k, s, k, 3).mean((2, 4)))
            if not allow_drop:
                seg = wp.to_torch(self.large.seg_data).view(self.n, self.side, self.side, 2)
                foam, scrub = self.workspace.layers
                mask = ((seg[..., 0] == foam) | (seg[..., 0] == scrub))
                mask &= seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                self.area = mask[:, b:self.side-b].sum((1, 2)).float()/k**2
        super().capture_image(allow_drop=allow_drop)
        if not allow_drop and self.lens:
            self.start_rgb = (self.rgb*255).round().byte()
            eye = wp.to_torch(self.d.cam_xpos)[:, self.cam]
            self.distance = (self.xyz-eye).norm(dim=1)


@pytest.mark.skipif("WRIST_RUN" not in os.environ, reason="requires mounted checkpoint")
@torch.no_grad()
def test_wide():
    run = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(run)
    w = cfg.wrist
    assert w.mount.enabled and w.latency.enabled and w.dr.scale and w.size == 32
    w.eval_seed = 97333
    setup(w.eval_seed)
    env = Wide(cfg)
    net = policy(env).eval()
    net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
    out = run/f"wide_{w.eval_seed}"
    out.mkdir(exist_ok=True)
    wide = Lens("wide", 125, 1920/1080)
    five = Lens("five", 86, 2592/1944)
    lenses = [Lens("matched", w.fovy, 1, fisheye=False), wide,
              Lens("crop", wide.horizontal, wide.aspect, crop=True), five,
              Lens("five_crop", five.horizontal, five.aspect, crop=True),
              Lens("rectilinear", wide.horizontal, wide.aspect, fisheye=False)]
    torch.testing.assert_close(lenses[0].project(env.base, w.fovy), env.base)
    scores = {}
    for lens in [None, *lenses]:
        env.lens = lens
        name = lens.name if lens else "trained"
        data = rollout(env, net, "live", False, lift="recovery")
        if not lens:
            starts, half = data["initial"], data["half"]
            scores[name] = dict(success=float(data["success"].mean()))
            np.savez(out/f"{name}.npz", q=starts, half=half, success=data["success"])
        else:
            np.testing.assert_array_equal(starts, data["initial"])
            np.testing.assert_array_equal(half, data["half"])
            dist, area = env.distance.cpu().numpy(), env.area.cpu().numpy()
            if lens == lenses[0]:
                distance = dist
                far = dist >= np.quantile(dist, .9)
                print("distance cm", np.percentile(dist*100, [0,50,90,100]), flush=True)
            np.testing.assert_array_equal(dist, distance)
            assert np.isfinite(area).all() and (area >= 0).all()
            scores[name] = {}
            for key, subset in [("all", np.ones_like(far)), ("far", far)]:
                a = area[subset]
                scores[name][key] = dict(
                    n=len(a), pixels=np.percentile(a, [10, 50, 90]).tolist(),
                    invisible=int((a == 0).sum()), below_four=int((a < w.workspace.min_pixels).sum()),
                    lifts=int(data["success"][subset].sum()), final=int(data["final"][subset].sum()))
            np.savez(out/f"{name}.npz", rgb=env.start_rgb.cpu().numpy(), distance=dist, area=area,
                     success=data["success"], final=data["final"], far=far)
        print(name, scores[name], flush=True)
        (out/"scores.json").write_text(json.dumps(scores, indent=2)+"\n")
