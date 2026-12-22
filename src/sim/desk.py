"""HiWonder square crop, antialiasing and world-fixed desk appearances.

The horizontal angle describes the whole sensor. Approximate the central
square with an equidistant lens. Preserving Warp's ray order matters as
it is tiled, while segmentation and RGB buffers are in raster order.
Surface graphics and optional raised peripheral objects have no contacts.
The raised objects participate in visibility tests and can occlude the target.
"""
import math

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from src.sim.scene import JAW_MATERIALS
from src.tasks.drawer import mask_channels


def enabled(w):
    return "hiwonder" in w and w.hiwonder.enabled


# Slot center, half dimensions in meters and shape. A cylinder has no Y extent field.
_PROPS = (
    ((.094, -.18), (.048, .032, .046)),
    ((.20, -.18), (.035, None, .064)),
    ((.306, -.18), (.042, .027, .012)),
    ((.094, .18), (.04, None, .04)),
    ((.20, .18), (.035, .029, .018)),
    ((.306, .18), (.042, .032, .052)),
    ((.388, -.062), (.033, None, .05)),
    ((.388, .062), (.032, .045, .031)),
)


def add_props(scene):
    for i, (_, size) in enumerate(_PROPS):
        cylinder = size[1] is None
        kind = mujoco.mjtGeom.mjGEOM_CYLINDER if cylinder else mujoco.mjtGeom.mjGEOM_BOX
        dims = [size[0], size[2], 0.] if cylinder else size
        scene.worldbody.add_geom(name=f"desk_item_{i}", type=kind, size=dims, pos=[0, 0, -1],
                                 group=2, contype=0, conaffinity=0)


class RaisedObjects:
    """Randomly occupy slots around the three exposed edges of the workspace."""
    def __init__(self, env):
        self.ids = [env.model.geom(f"desk_item_{i}").id for i in range(len(_PROPS))]
        self.z = env.q.new_tensor([size[2] for _, size in _PROPS])
        self.slots = env.q.new_tensor([slot for slot, _ in _PROPS])
        self.tint = env.q.new_tensor([.26, .23, .42])
        self.base = env.q.new_tensor([.72, .64, .18])
        self.positions = [wp.to_torch(env.d.geom_xpos)]
        if env.latency:
            self.positions.append(wp.to_torch(env.latency.camera.geom_xpos))

    def reset(self, rgba, probability):
        r = torch.rand(len(rgba), len(self.ids), 7, device="cuda")
        xy = self.slots + (r[:, :, :2]-.5)*.045
        z = torch.where(r[:, :, 2] < probability, self.z, -1.)
        for positions in self.positions:
            positions[:, self.ids, :2] = xy
            positions[:, self.ids, 2] = z
        rgb = r[:, :, 3:6]
        yellow = rgb*self.tint+self.base
        rgba[:, self.ids, :3] = torch.where(r[:, :, 6:] < .45, yellow, rgb)


def project(uv, angle, fisheye):
    radius = uv.norm(dim=-1, keepdim=True)
    theta = radius*angle if fisheye else torch.atan(radius*math.tan(angle))
    return torch.cat((uv*torch.sin(theta)/radius.clamp_min(1e-8), -torch.cos(theta)), -1)


@wp.func
def _stationery(x: float, y: float, seed: float, style: int, base: wp.vec3):
    # A rotated lattice gives each patch its own object, scale and pigment.
    a = seed*1.8
    u = (x*wp.cos(a)+y*wp.sin(a))*8.0+seed*3.0
    v = (y*wp.cos(a)-x*wp.sin(a))*8.0
    cell = wp.floor(u)*17.0 + wp.floor(v)*73.0 + seed*53.0
    t = 0.5+0.5*wp.sin(cell)
    dx = u-wp.floor(u)-0.5
    dy = v-wp.floor(v)-0.5
    ink = wp.vec3(0.52+0.38*wp.sin(cell*2.7), 0.45+0.36*wp.cos(cell), 0.47+0.38*wp.sin(cell*1.6))
    if style == 4 and wp.sin(cell*3.1) > 0.0:
        # Foam-colored pens, discs and lined cards, independent of the target.
        ink = wp.vec3(0.82+0.15*wp.sin(cell), 0.73+0.13*wp.sin(cell), 0.36+0.21*wp.cos(cell))
    if style == 5 and wp.cos(cell*3.4) > -0.5:
        ink = wp.vec3(.89+.08*wp.sin(cell), .8+.09*wp.sin(cell), .4+.15*wp.cos(cell))
    color = base
    if style == 1:
        # Held-out peripherals, dark keycaps with white legends and a cable.
        if wp.abs(dx) < 0.45 and wp.abs(dy) < 0.38:
            color = wp.vec3(0.04, 0.05, 0.07)
            if wp.frac(u*6.0+60.0) > 0.12 and wp.frac(v*6.0+60.0) > 0.12:
                color = wp.vec3(0.19, 0.2, 0.23)
                if wp.frac(v*6.0+60.0) < 0.26:
                    color = wp.vec3(0.73, 0.73, 0.74)
        if wp.abs(wp.sin(u*2.0)-wp.sin(v*1.1)) < 0.055:
            color = wp.vec3(0.85, 0.15, 0.11)
    elif style == 2 or style == 3:
        # Held-out colored rings, yellow notes and diagonal tape.
        r = wp.sqrt(dx*dx+dy*dy)
        if t < 0.5 and r > 0.18 and r < 0.37:
            color = ink
        if t >= 0.5 and wp.abs(dx+0.25*dy) < 0.26 and wp.abs(dy) < 0.24:
            color = wp.vec3(0.92, 0.84, 0.38)
            if style == 3:
                color = wp.vec3(0.38, 0.84, 0.92)
        if wp.abs(wp.sin(2.5*u+v)) < 0.11:
            color = wp.vec3(0.12, 0.38, 0.55)
    elif t < 0.35:
        if wp.abs(dx) < 0.34 and wp.abs(dy) < 0.24:
            color = ink
            if style != 5 and wp.abs(dx) < 0.28 and wp.abs(wp.sin(46.0*dy)) < 0.2:
                color = ink*0.52
    elif t < 0.65:
        if dx*dx+dy*dy < 0.07:
            color = ink
    elif t < 0.94:
        if wp.abs(dx+t*dy) < 0.06 and wp.abs(dy) < 0.4:
            color = ink
    return color


@wp.kernel
def _resolve(src: wp.array3d[wp.vec3], ids: wp.array2d[wp.vec2i],
             rays: wp.array2d[wp.vec3], origin: wp.array2d[wp.vec3],
             rot: wp.array2d[wp.mat33], cam: int, floor: int,
             classes: wp.array[int], params: wp.array2d[float],
             board: wp.vec2, k: int,
             rgb: wp.array3d[wp.vec3], masks: wp.array4d[float]):
    i, y, x = wp.tid()
    color = wp.vec3(0.0)
    sponge = float(0.0)
    jaw = float(0.0)
    tray = float(0.0)
    handle = float(0.0)
    for j in range(k*k):
        row = y*k+j//k
        col = x*k+j%k
        geom = ids[i, row*src.shape[2]+col][0]
        sample = src[i, row, col]
        if geom == floor:
            ray = rot[i, cam] @ rays[row, col]
            eye = origin[i, cam]
            hit = eye-ray*(eye[2]/wp.min(-0.00001, ray[2]))
            u = hit[0]-params[i, 0]
            v = hit[1]-params[i, 1]
            grain = params[i, 6]*wp.sin(430.0*v+3.0*wp.sin(52.0*u))
            desk = wp.vec3(params[i, 2], params[i, 3], params[i, 4])*(1.0+grain)
            if wp.abs(u) < board[0] and wp.abs(v) < board[1]:
                sample = wp.lerp(desk, sample, params[i, 5])
            else:
                sample = desk
                if params[i, 7] > 0.5 and (wp.abs(hit[0]-params[i, 9]) > params[i, 10]
                                            or wp.abs(hit[1]-params[i, 11]) > params[i, 12]):
                    sample = _stationery(hit[0], hit[1], params[i, 8], int(params[i, 13]), desk)
        elif geom >= 0:
            cls = classes[geom]
            if cls == 1:
                sponge += 1.0
            elif cls == 2:
                jaw += 1.0
            elif cls == 3:
                tray += 1.0
            elif cls == 4:
                handle += 1.0
        color += sample
    weight = 1.0/float(k*k)
    rgb[i, y, x] = color*weight
    masks[i, y, x, 0] = sponge*weight
    masks[i, y, x, 1] = jaw*weight
    if masks.shape[3] >= 3:
        masks[i, y, x, 2] = tray*weight
    if masks.shape[3] == 4:
        masks[i, y, x, 3] = handle*weight


def mask_classes(model, layers, channels):
    """Classify visible geom IDs. Channel zero covers the current retrieval target."""
    jaw_materials = {model.material(name).id for name in JAW_MATERIALS}
    payload = model.body("wrist_payload").id
    moving = model.body("drawer").id if channels > 2 else None
    classes = [0]*model.ngeom
    for i in range(model.ngeom):
        if i in layers:
            classes[i] = 1
        elif model.geom_matid[i] in jaw_materials and model.geom_bodyid[i] != payload:
            classes[i] = 2
        elif model.geom_bodyid[i] == moving:
            classes[i] = 3
    if channels == 4:
        for name in ("pull_bar", "pull_left", "pull_right"):
            classes[model.geom(name).id] = 4
    return classes


class Desk:
    def __init__(self, env):
        w = env.w
        self.cfg = c = w.hiwonder
        self.scale = 1 if w.input_mode == "native" else 2
        self.half_angle = math.radians(c.horizontal_deg)/(2*c.aspect)
        if not (0 <= c.scale_jitter < 1 and 0 <= c.blur_max <= 1
                and 0 <= c.wood_probability <= 1 and 0 <= c.plain_probability <= 1
                and 0 <= c.clutter_probability <= 1 and 0 <= c.decoy_probability <= 1):
            raise ValueError("Check desk probabilities, blur and lens jitter")
        self.cam = env.model.camera("wrist").id
        side = w.size*c.samples
        self.src = wp.empty((env.n, side, side), dtype=wp.vec3)
        self.tiled = wp.to_torch(env.rc.ray)
        self.uv = self.tiled[:, :2]/(-self.tiled[:, 2:]*math.tan(math.radians(w.fovy/2)))
        axis = (torch.arange(side, device="cuda")+0.5)*(2/side)-1
        self.grid = torch.stack(torch.meshgrid(axis, -axis, indexing="xy"), -1)
        self.rays = torch.empty((side, side, 3), device="cuda")
        channels = mask_channels(w)
        self.masks = torch.empty((env.n, w.size, w.size, channels), device="cuda")
        self.params = torch.empty((env.n, 14), device="cuda")
        low, high = env.workspace.xy_low, env.workspace.xy_high
        self.center = (low+high)/2
        self.clear = (high-low)/2+env.workspace.nominal[:2]
        self.board = wp.vec2(*(w.checker.square_m*n/2 for n in c.board_cells))
        classes = mask_classes(env.model, env.workspace.layers, channels)
        self.classes = wp.array(classes, dtype=int)
        self.evaluation = env.audit
        self.brick = bool(env.drawer) and w.drawer.object == "brick"
        self.foam, self.scrub = env.workspace.layers
        self.rgba = wp.to_torch(env.m.geom_rgba)
        self.nominal_foam = self.rgba[0, self.foam, :3].clone()
        self.nominal_scrub = self.rgba[0, self.scrub, :3].clone()
        self.neutral = (w.checker.dark+w.checker.light)/2
        self.props = RaisedObjects(env) if not self.evaluation and c.raised_probability else None

    def lens(self, scale, fisheye=True):
        angle = self.half_angle*scale
        self.tiled.copy_(project(self.uv, angle, fisheye))
        self.rays.copy_(project(self.grid, angle, fisheye))

    def reset(self, strength=1.):
        c = self.cfg
        if self.props:
            self.props.reset(self.rgba, c.raised_probability*strength)
        scale = 1. if self.evaluation else 1+(2*torch.rand((), device="cuda")-1)*(c.scale_jitter*strength)
        self.lens(scale)
        p = self.params
        r = torch.rand(len(p), 18, device="cuda")
        p[:, :2] = self.center+(2*r[:, :2]-1)*(c.board_offset_m*strength)
        p[:, 2:5] = (0.07+0.69*r[:, 2:3]+0.24*(r[:, 3:6]-0.5)).clamp(0.03, 0.9)
        p[:, 5] = (r[:, 6] >= c.plain_probability)*(0.4+0.6*r[:, 7])
        p[:, 6] = 0.18*r[:, 8]
        if c.wood_probability:
            red = 0.32+0.5*r[:, 2]
            wood = torch.stack((red, red*(0.48+0.38*r[:, 4]), red*(0.22+0.32*r[:, 5])), 1)
            warm = r[:, 3] < c.wood_probability
            p[:, 2:5] = torch.where(warm[:, None], wood, p[:, 2:5])
            p[:, 6] += warm*0.06*r[:, 8]
        clutter = c.clutter_probability*strength
        p[:, 7] = (r[:, 9] < clutter).float()
        p[:, 8] = r[:, 10]
        p[:, 9:13:2] = self.center
        p[:, 10:13:2] = self.clear
        # The style must live in device memory for captured CUDA graphs.
        p[:, 13] = 4*(r[:, 9] < clutter*c.decoy_probability)
        if self.props:
            # Mix in solid, brighter stationery closer to the working area.
            p[:, 10:13:2] *= torch.empty_like(p[:, 10:13:2]).uniform_(.78, 1.05)
            p[:, 13] += (p[:, 13] == 4) & (r[:, 9] < clutter*c.decoy_probability*.7)
        self.blur = (c.blur_max*strength*r[:, 11]**3)[:, None, None, None]
        if self.brick:
            # Vary the shade of the entire brick together, preserving its red hue.
            red = self.nominal_foam*(.85+.3*r[:, 12:13])
            self.rgba[:, self.foam, :3] = red
            self.rgba[:, self.scrub, :3] = red
        else:
            # Correlate R and G to retain the pale yellow cue.
            foam = 0.7+0.28*r[:, 12]
            self.rgba[:, self.foam, :3] = torch.stack(
                (foam, foam-0.18*r[:, 13], 0.2+0.46*r[:, 14]), 1)
            self.rgba[:, self.scrub, :3] = torch.stack(
                (0.04+0.16*r[:, 15], 0.18+0.26*r[:, 16], 0.06+0.42*r[:, 17]), 1)

        if strength < 1:
            # Move from a centered, full-contrast checker and the mounted sponge colors.
            p[:, 2:5].sub_(self.neutral).mul_(strength).add_(self.neutral)
            p[:, 5].sub_(1).mul_(strength).add_(1)
            p[:, 6].mul_(strength)
            self.rgba[:, self.foam, :3].lerp_(self.nominal_foam, 1-strength)
            self.rgba[:, self.scrub, :3].lerp_(self.nominal_scrub, 1-strength)

    def resolve(self, env, data):
        mjw.get_rgb(env.rc, 0, self.src)
        wp.launch(_resolve, env.image.shape, inputs=[
            self.src, env.rc.seg_data, wp.from_torch(self.rays, dtype=wp.vec3),
            data.cam_xpos, data.cam_xmat, self.cam, env.floor, self.classes,
            wp.from_torch(self.params), self.board, self.cfg.samples,
            env.image, wp.from_torch(self.masks)])

    def expose(self, env, dropped):
        pixels = env.rendered.permute(0, 3, 1, 2)
        radius = self.scale
        blurred = torch.nn.functional.avg_pool2d(pixels, 2*radius+1, 1, radius, count_include_pad=False)
        pixels.lerp_(blurred, self.blur)
        mask = torch.nn.functional.avg_pool2d(self.masks.permute(0, 3, 1, 2), 2*self.scale)
        self.labels = mask if dropped is None else torch.where(dropped[:, None, None, None], self.labels, mask)
