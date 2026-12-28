"""Workspace resets for the lift task.

Build a bank of arm poses and world-to-camera transforms at startup. Draw
fresh sponge geometry per world on CUDA, propose arms looking at the sponge
and reject using actual first-hit pixels and contacts. Neither segmentation
nor reset parameters enter the policy.
"""
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from src.sim.contacts import LOOSE_OBJECT
from src.sim.geometry import CUBE_TAG_SITE_NAME, REST_FACES
from src.sim.scene import LAYERS, layer_shapes, mounted


@wp.kernel
def _blocked(count: wp.array[int], ids: wp.array[int], pairs: wp.array[wp.vec2i],
             cube: int, jaw: wp.array[int], floor: int, blocked: wp.array[int]):
    i = wp.tid()
    if i < count[0]:
        a, b = pairs[i][0], pairs[i][1]
        if not (((a == cube or jaw[a] == LOOSE_OBJECT) and b == floor)
                or (a == floor and (b == cube or jaw[b] == LOOSE_OBJECT))):
            wp.atomic_or(blocked, ids[i], 1)


def _arm_bank(env, rng):
    """Sample in joint space and reject poses outside the Cartesian box."""
    w, model = env.w, env.model
    cfg = w.workspace
    data = mujoco.MjData(model)
    # Keep the sponge out of the way until a particular episode is sampled.
    data.qpos[env.cube_index:env.cube_index+3] = [1, 1, 1]
    cam = model.camera("wrist").id
    maps = env.drive.limiter.jm
    joints = maps.qposadr()
    low, high = np.array(cfg.joint_low), np.array(cfg.joint_high)
    if (low < maps.xml_low()).any() or (high > maps.xml_high()).any() or (low >= high).any():
        raise ValueError("Invalid start joint ranges")
    lo, hi = np.array(cfg.ee_low), np.array(cfg.ee_high)
    poses, transforms = [], []
    for _ in range(cfg.max_attempts):
        for q in rng.uniform(low, high, size=(w.bank_size*8, model.nu)):
            data.qpos[joints] = q
            mujoco.mj_kinematics(model, data)
            ee = data.site_xpos[env.ee_id]
            if (ee < lo).any() or (ee > hi).any():
                continue
            mujoco.mj_camlight(model, data)
            rotation = data.cam_xmat[cam].reshape(3, 3)
            if rotation[2, 2] < cfg.min_camera_down or data.cam_xpos[cam, 2] < cfg.camera_clearance:
                continue
            mujoco.mj_fwdPosition(model, data)
            if data.ncon:
                continue
            poses.append(q)
            transforms.append(np.vstack([rotation, -data.cam_xpos[cam] @ rotation]))
            if len(poses) == w.bank_size:
                return np.array(poses), torch.tensor(np.hstack(transforms), device=env.q.device,
                                                      dtype=torch.float32)
    raise RuntimeError(f"Only {len(poses)}/{w.bank_size} workspace poses found. Check start bounds")


class Workspace:
    def __init__(self, env, rng):
        self.cfg = cfg = env.w.workspace
        if not 1 <= cfg.min_pixels <= env.w.size**2:
            raise ValueError("Invalid minimum visible pixel count")
        self.nominal = torch.tensor(env.model.geom_size[env.obj], device="cuda", dtype=torch.float32)
        if not 0 <= cfg.size_jitter < 2*float(self.nominal.min()):
            raise ValueError("Sponge size jitter would allow non-positive lengths")
        self.xy_low = torch.tensor(list(cfg.xy_low), device="cuda")
        self.xy_high = torch.tensor(list(cfg.xy_high), device="cuda")
        self.poses, self.transforms = _arm_bank(env, rng)
        self.tangent = math.tan(math.radians(env.w.fovy)/2)
        tilts, vertical = zip(*REST_FACES.values())
        self.tilts = torch.tensor(np.array(tilts), device="cuda", dtype=torch.float32)
        self.vertical = torch.tensor(vertical, device="cuda")
        self.blocked = wp.zeros(env.n, dtype=int)
        self.seg = wp.to_torch(env.rc.seg_data)
        self.radius = wp.to_torch(env.m.geom_rbound)[:, env.obj]
        self.tag_z = wp.to_torch(env.m.site_pos)[:, env.model.site(CUBE_TAG_SITE_NAME).id, 2]
        self.layers = [env.model.geom(name).id for name in LAYERS] if mounted(env.w) else []

    def resize(self, env):
        half = env.half
        self.radius.copy_(half.norm(dim=1))
        self.tag_z.copy_(half[:, 2])
        bounds = wp.to_torch(env.m.geom_aabb)
        bounds[:, env.obj, 1] = half
        if self.layers:
            shapes = layer_shapes(half[:, 2], env.w.mount.scrub_fraction)
            for geom, (height, center) in zip(self.layers, shapes, strict=True):
                size = wp.to_torch(env.m.geom_size)[:, geom]
                size[:, :2].copy_(half[:, :2])
                size[:, 2].copy_(height)
                wp.to_torch(env.m.geom_pos)[:, geom, 2].copy_(center)
                bounds[:, geom, 1] = size
                wp.to_torch(env.m.geom_rbound)[:, geom].copy_(size.norm(dim=1))

    def _sponge(self, env):
        n = env.n
        half = self.nominal.expand(n, -1).clone()
        retry = torch.ones(n, device="cuda", dtype=torch.bool)
        for _ in range(self.cfg.max_attempts):
            sample = self.nominal + (torch.rand_like(half)-0.5)*self.cfg.size_jitter
            half = torch.where(retry[:, None], sample, half)
            retry = (half[:, 1:] >= half[:, :-1]).any(1)
            if not retry.any():
                break
        else:
            raise RuntimeError("Failed to draw strictly ordered sponge sides")
        half[:env.easy_count] = self.nominal
        env.half.copy_(half)
        self.resize(env)

        face = torch.randint(len(self.tilts), (n,), device="cuda")
        env.base_z = half.gather(1, self.vertical[face, None]).squeeze(1)
        env.base_z[:env.easy_count] = self.nominal[2]
        env.xyz[:, 2] = env.base_z
        # Compose a uniform world yaw with one of the CPU lift's six rest tilts.
        angle = (torch.rand(n, device="cuda")-0.5)*math.pi
        c, s = angle.cos(), angle.sin()
        w, x, y, z = self.tilts[face].unbind(1)
        env.sponge[:, 3:] = torch.stack([c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w], 1)

    def sponge_pixels(self, env):
        ids = self.seg[..., 0]
        sponge = ((ids == self.layers[0]) | (ids == self.layers[1])) if self.layers else ids == env.obj
        return sponge & (self.seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

    def visible_pixels(self, env):
        if env.desk:
            return env.desk.masks[..., 0].sum((1, 2))
        return self.sponge_pixels(env).sum(1)

    def _workspace_proposal(self, env, move):
        # A sponge overlapping the shoulder can be invalid for every arm
        # pose. Redraw xy on collision, keeping the sampled face and size.
        if env.sort and env.sort.pair:
            xyz = env.sort.pair.midpoint
        elif env.machine or env.sort:
            xyz = env.xyz
        elif env.drawer:
            xyz = env.drawer.target.expand(env.n, -1)
        else:
            xyz = env.xyz[env.easy_count:]
            xy = self.xy_low + torch.rand_like(xyz[:, :2])*(self.xy_high-self.xy_low)
            xyz[:, :2] = torch.where(move[:, None], xy, xyz[:, :2])
        xyz1 = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
        local = (xyz1 @ self.transforms).view(len(xyz), -1, 3)
        in_view = local[:, :, :2].abs().amax(2) < -local[:, :, 2]*self.tangent
        radius = self.radius[env.easy_count:, None]
        in_view &= local.square().sum(2) > (radius+self.cfg.camera_clearance).square()
        scores = torch.rand(in_view.shape, device="cuda")
        proposed = scores.masked_fill(~in_view, -1).argmax(1)
        return env.bank[proposed], ~in_view.any(1)

    def place(self, env):
        pair = env.sort.pair if env.sort else None
        if env.sort:
            support = env.floor
        elif env.machine:
            support = env.machine.support
        elif env.drawer:
            support = env.drawer.support
            # reset_data restores the flat pose on the tray.
            env.base_z = env.xyz[:, 2].clone()
        else:
            support = env.floor
            self._sponge(env)
        env.rc.render_seg.fill_(True)
        retry = torch.ones(env.n, dtype=torch.bool, device="cuda")
        move = retry
        # PPO shuffles episodes. Keep the two groups contiguous for batched
        # proposals and preserve each world's group across rejection sampling.
        k = env.easy_count
        starts = env.bank.new_zeros((env.n, env.bank.size(1)))
        for attempt in range(1, self.cfg.max_attempts+1):
            if k:
                close, xy, quaternion = env.close_starts(k)
                mask = retry[:k, None]
                starts[:k] = torch.where(mask, close, starts[:k])
                env.xyz[:k, :2] = torch.where(mask, xy, env.xyz[:k, :2])
                env.sponge[:k, 3:] = torch.where(mask, quaternion, env.sponge[:k, 3:])
            if k < env.n:
                proposed, unseen = self._workspace_proposal(env, move[k:])
                starts[k:] = torch.where(retry[k:, None], proposed, starts[k:])
            q, raw = starts.chunk(2, 1)
            env.q[:, env.joints] = q
            env.render()
            mjw.collision(env.m, env.d)
            self.blocked.zero_()
            wp.launch(_blocked, env.d.naconmax, inputs=[
                env.d.nacon, env.d.contact.worldid, env.d.contact.geom,
                env.obj, env.jaw, support, self.blocked])
            move = wp.to_torch(self.blocked) != 0
            if k < env.n:
                move[k:] |= unseen
            if env.drawer:
                pixels = (self.seg[..., 0] == env.drawer.handle).sum(1)
                move |= self.visible_pixels(env) > 0
            else:
                pixels = self.visible_pixels(env)
            if pair:
                # The requested subject must never change pose rejection.
                brick = (self.seg[..., 0] == pair.geom).sum(1)
                if env.sort.controls:
                    pixels.masked_fill_(~env.sort.show_sponge, self.cfg.min_pixels)
                    brick.masked_fill_(~env.sort.show_brick, self.cfg.min_pixels)
                pixels = torch.minimum(pixels, brick)
                for geom in pair.ids[2:]:
                    pixels = torch.minimum(pixels, (self.seg[..., 0] == geom).sum(1))
            if env.machine and env.machine.c.single_tray:
                # The delivery starts should expose the available drawer in wrist RGB.
                _, end, near, far = env.machine.tray_ids
                ids = self.seg[..., 0]
                walls = (ids == end) | (ids == near) | (ids == far)
                move |= env.machine.output & (walls.sum(1) < self.cfg.min_pixels)
            retry = (pixels < self.cfg.min_pixels) | move
            if env.noise_model:
                eye = wp.to_torch(env.d.cam_xpos)[:, env.noise_model.cam]
                retry |= (eye[:, 2] < self.cfg.camera_clearance)
                retry |= (eye-env.xyz).norm(dim=1) < self.radius+self.cfg.camera_clearance
            if not retry.any():
                if not env.desk and not (env.sort and env.sort.masks is not None):
                    env.rc.render_seg.fill_(False)
                self.attempts = attempt
                return q, raw
        raise RuntimeError(f"{int(retry.sum())} starts still occluded or colliding "
                           f"after {self.cfg.max_attempts} attempts")
