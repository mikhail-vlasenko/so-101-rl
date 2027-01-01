"""Visible semantic coverage from the same wrist raster used for RGB."""
import math

import mujoco
import torch

from src.sim.scene import JAW_MATERIALS
from src.policy.workbench_spec import resolve_workbench
from src.workbench.world import TRAYS, visible_geoms


class Masks:
    def __init__(self, model, sort, device):
        spec = resolve_workbench(sort)
        jaws = {model.material(name).id for name in JAW_MATERIALS}
        payload = model.body("wrist_payload").id
        classes = torch.zeros(model.ngeom+1, spec.mask_channels)
        classes[list(visible_geoms(model, spec.objects[0])), 0] = 1
        if len(spec.objects) >= 2:
            classes[list(visible_geoms(model, spec.objects[1])), 1] = 1
        extra_start = 6 if spec.fixtures else 4
        for channel, name in enumerate(spec.objects[2:], extra_start):
            classes[list(visible_geoms(model, name)), channel] = 1
        for i in range(model.ngeom):
            geom = model.geom(i)
            body = model.body(int(geom.bodyid[0]))
            if model.geom_matid[i] in jaws and body.id != payload:
                classes[i, 2] = 1
            elif body.name in TRAYS:
                classes[i, 3] = 1
            elif spec.fixtures and body.name == "drawer":
                classes[i, 4] = 1
            elif spec.fixtures and body.name in ("switch", "toggle"):
                classes[i, 5] = 1
        self.classes = classes.to(device)

    def labels(self, seg):
        ids, kinds = seg.unbind(-1)
        ids = ids.masked_fill(kinds != int(mujoco.mjtObj.mjOBJ_GEOM), -1)
        side = math.isqrt(ids.size(1))
        if side * side != ids.size(1) or side % 16:
            raise ValueError(f"Expected square segmentation map divisible by 16, got {ids.size(1)} pixels")
        pixels = self.classes[ids.long()].view(len(seg), side, side, -1)
        return torch.nn.functional.avg_pool2d(pixels.permute(0, 3, 1, 2), side // 16)
