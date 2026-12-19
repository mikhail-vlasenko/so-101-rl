"""Observation randomization for the wrist camera and joint encoders.

The mount moves in the gripper frame before rendering. Exposure, color
balance and encoder offsets are stable within an episode. Sample read
noise once per tick, independent of how often the actor is queried.
"""
import math

import torch
import warp as wp
from mujoco_warp._src.math import axis_angle_to_quat, mul_quat


@wp.kernel
def _rotate(cam: int, nominal: wp.quat, axes: wp.array[wp.vec3], angles: wp.array[float],
            orientations: wp.array2d[wp.quat]):
    i = wp.tid()
    delta = axis_angle_to_quat(wp.normalize(axes[i]), angles[i])
    orientations[i, cam] = mul_quat(nominal, delta)


class SensorNoise:
    def __init__(self, env):
        self.cfg = env.w.dr
        self.n = env.n
        self.generator = torch.Generator(device="cuda").manual_seed(env.w.seed)
        self.cam = env.model.camera("wrist").id
        self.origin = wp.to_torch(env.m.cam_pos)[:, self.cam].clone()
        self.orientation = wp.quat(*env.model.cam_quat[self.cam])
        self.interval = env.model.opt.timestep*env.steps

    def _uniform(self, width, magnitude):
        values = torch.rand(self.n, width, device="cuda", generator=self.generator)
        return (values*2-1)*(self.cfg.scale*magnitude)

    def _normal(self, shape, sigma):
        return torch.randn(shape, device="cuda", generator=self.generator)*(self.cfg.scale*sigma)

    def reset(self, env):
        cfg = self.cfg
        axes = torch.randn(self.n, 3, device="cuda", generator=self.generator)
        angles = self._uniform(1, math.radians(cfg.angle_deg)).flatten()
        wp.launch(_rotate, self.n, inputs=[
            self.cam, self.orientation, wp.from_torch(axes, dtype=wp.vec3),
            wp.from_torch(angles), env.m.cam_quat])
        wp.to_torch(env.m.cam_pos)[:, self.cam] = self.origin + self._uniform(3, cfg.position_m)
        exposure = 1+self._uniform(1, cfg.exposure)
        colors = 1+self._uniform(3, cfg.white_balance)
        self.gain = (exposure*colors)[:, None, None, :]
        self.bias = self._normal(env.actions.shape, cfg.encoder_bias)
        self.error = self._normal(env.actions.shape, cfg.encoder_noise)
        self.velocity_error = torch.zeros_like(self.error)
        self.readout = self._normal(env.rendered.shape, cfg.read_noise)

    def advance(self):
        new = self._normal(self.error.shape, self.cfg.encoder_noise)
        self.velocity_error = (new-self.error)/self.interval
        self.error = new
        self.readout = self._normal(self.readout.shape, self.cfg.read_noise)

    def image(self, rgb):
        return (rgb*self.gain + self.readout).clamp_(0, 1)


class SceneLighting:
    """Episode-constant per-world illumination and neutral checker tint on GPU."""

    def __init__(self, env):
        self.cfg = env.w.mount
        self.n = env.n
        self.direction = wp.to_torch(env.m.light_dir)[:, 0]
        self.diffuse = wp.to_torch(env.m.light_diffuse)[:, 0]
        self.nominal = self.diffuse.clone()
        self.table = wp.to_torch(env.m.mat_rgba)[:, env.model.material("groundplane").id, :3]
        if not (0 <= self.cfg.light_tilt_deg < 90):
            raise ValueError("Invalid light tilt")

    def _gain(self, limits, tint):
        low, high = limits
        if not (0 < low <= high and 0 <= tint < 1):
            raise ValueError("Invalid scene light or tabletop variation")
        brightness = torch.empty(self.n, 1, device="cuda").uniform_(low, high)
        warmth = torch.empty_like(brightness).uniform_(-tint, tint)
        return torch.cat((1+warmth, torch.ones_like(warmth), 1-warmth), 1)*brightness

    def reset(self, strength=1.):
        tilt = torch.rand(self.n, device="cuda")*math.radians(self.cfg.light_tilt_deg*strength)
        az = torch.rand_like(tilt)*(2*math.pi)
        self.direction.copy_(torch.stack((tilt.sin()*az.cos(), tilt.sin()*az.sin(), -tilt.cos()), 1))
        self.diffuse.copy_(self.nominal*self._gain(self.cfg.light_gain, self.cfg.light_tint))
        self.table.copy_(self._gain(self.cfg.board_gain, self.cfg.board_tint).clamp_max_(1))
        if strength < 1:
            self.diffuse.lerp_(self.nominal, 1-strength)
            self.table.sub_(1).mul_(strength).add_(1)
