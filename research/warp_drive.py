"""Opt-in benchmark of the calibrated drive on CUDA.

Mirror src.units, ServoTargetLimiter and ServoProfile for a resident action
sequence. Gravity is evaluated on a separate stationary arm (zero play)
using Warp inverse dynamics. The raw integer sequence is checked against
CPU MuJoCo in review_warp.py. This path never communicates with hardware.
"""

import mujoco_warp as mjw
import numpy as np
import warp as wp

from real.calib.compliance import _INVERT_ITERS, motor_dofadr
from src.servo_profile import ServoProfile
from src.servo_target import ServoTargetLimiter
from src.units import SERVO_DEADZONE_RAW, SERVO_RAW_UNIT_RAD


@wp.kernel
def _request(actions: wp.array3d[float], tick: wp.array[int], scale: float,
             unit: float, deadzone: float, low: wp.array[wp.float64], high: wp.array[wp.float64],
             joints: wp.array[int], target: wp.array2d[wp.float64],
             request: wp.array2d[wp.float64], q: wp.array2d[float]):
    w, j = wp.tid()
    value = wp.clamp(actions[tick[0], w % actions.shape[1], j], -1.0, 1.0)
    delta = value * scale / unit
    units = wp.rint(delta) if wp.abs(delta) >= deadzone else 0.0
    goal = wp.clamp(target[w, j] + wp.float64(units * unit), low[j], high[j])
    request[w, j] = goal
    q[w, joints[j]] = float(goal)


@wp.kernel
def _invert(request: wp.array2d[wp.float64], joints: wp.array[int], dof: wp.array[int],
            compliance: wp.array[wp.float64], bias_force: wp.array2d[float],
            encoded: wp.array2d[wp.float64], q: wp.array2d[float]):
    w, j = wp.tid()
    encoded[w, j] = request[w, j] + compliance[j] * wp.float64(bias_force[w, dof[j]])
    q[w, joints[j]] = float(encoded[w, j])


@wp.kernel
def _limit(encoder: wp.array2d[wp.float64], q: wp.array2d[float], joints: wp.array[int], bias: wp.array[wp.float64],
           low: wp.array[wp.float64], high: wp.array[wp.float64],
           lo: wp.array[float], hi: wp.array[float], limit: float,
           raw: wp.array2d[float], tick: wp.array[int], history: wp.array3d[float]):
    w, j = wp.tid()
    i = joints[j]
    # Avoid an additional fp32 rounding at a half-count boundary.
    fraction = (encoder[w, j] + bias[j] - low[j]) / (high[j] - low[j])
    encoded = wp.float64(lo[j]) + fraction * wp.float64(hi[j] - lo[j])
    command = wp.clamp(float(wp.rint(encoded)), lo[j], hi[j])
    limited = raw[w, j] + wp.clamp(command - raw[w, j], -limit, limit)
    raw[w, j] = limited
    if w < history.shape[0]:
        history[w, tick[0], j] = limited
    decoded = wp.float64(limited - lo[j]) / wp.float64(hi[j] - lo[j])
    encoder[w, j] = low[j] + decoded * (high[j] - low[j]) - bias[j]
    q[w, i] = float(encoder[w, j])


@wp.kernel
def _profile(encoder: wp.array2d[wp.float64], dof: wp.array[int],
             compliance: wp.array[wp.float64], bias_force: wp.array2d[float],
             dt: wp.float64, speed: wp.float64, accel: wp.float64, target: wp.array2d[wp.float64],
             pos: wp.array2d[wp.float64], vel: wp.array2d[wp.float64], out: wp.array3d[float]):
    w, j = wp.tid()
    start = target[w, j]
    goal = encoder[w, j] - compliance[j] * wp.float64(bias_force[w, dof[j]])
    target[w, j] = goal
    p = pos[w, j]
    v = vel[w, j]
    for k in range(out.shape[0]):
        diff = start + wp.float64(k+1) / wp.float64(out.shape[0]) * (goal - start) - p
        desired = wp.sign(diff) * wp.min(speed, wp.sqrt(wp.float64(2.0) * accel * wp.abs(diff)))
        v += wp.clamp(desired - v, -accel * dt, accel * dt)
        p += v * dt
        out[k, w, j] = float(p)
    pos[w, j] = p
    vel[w, j] = v


class Drive:
    def __init__(self, model, m, n, trace, steps):
        self.m = m
        self.scale = float(trace["scale"])
        limiter = ServoTargetLimiter(model, self.scale)
        maps = limiter.jm
        assert np.all(maps.cal_max() > maps.cal_min())
        self.limit = float(limiter.max_raw_delta)
        self.lo = wp.array(maps.cal_min(), dtype=float)
        self.hi = wp.array(maps.cal_max(), dtype=float)
        self.low = wp.array(maps.xml_low(), dtype=wp.float64)
        self.high = wp.array(maps.xml_high(), dtype=wp.float64)
        self.joints = wp.array(maps.qposadr(), dtype=int)
        self.dof = wp.array(motor_dofadr(model), dtype=int)
        self.bias = wp.array(limiter.qpos_bias, dtype=wp.float64)
        self.compliance = wp.array(limiter.compliance, dtype=wp.float64)
        self.profile = ServoProfile(model.nu)
        self.dt = model.opt.timestep
        self.gravity = mjw.make_data(model, nworld=n, nconmax=0, njmax=0)
        self.actions = wp.array(trace["commands"], dtype=float)
        self.tick = wp.zeros(1, dtype=int)
        self.shape = (n, model.nu)
        self.encoder = wp.empty(self.shape, dtype=wp.float64)
        self.request = wp.empty(self.shape, dtype=wp.float64)
        self.target = wp.empty(self.shape, dtype=wp.float64)
        self.raw = wp.empty(self.shape)
        self.pos = wp.empty(self.shape, dtype=wp.float64)
        self.vel = wp.empty(self.shape, dtype=wp.float64)
        self.out = wp.empty((steps, n, model.nu))
        self.initial = wp.array(np.tile(trace["act"], (n//len(trace["q"]), 1)), dtype=wp.float64)
        self.start = wp.array(np.tile(trace["raw"][:, 0], (n//len(trace["q"]), 1)), dtype=float)
        self.history = wp.empty(trace["raw"][:, 1:].shape)

    def reset(self):
        self.tick.zero_()
        wp.copy(self.raw, self.start)
        wp.copy(self.target, self.initial)
        wp.copy(self.pos, self.initial)
        self.vel.zero_()

    def torque(self):
        mjw.kinematics(self.m, self.gravity)
        mjw.com_pos(self.m, self.gravity)
        mjw.com_vel(self.m, self.gravity)
        mjw.rne(self.m, self.gravity)

    def compute(self):
        g = self.gravity
        wp.launch(_request, self.shape, inputs=[
            self.actions, self.tick, self.scale, SERVO_RAW_UNIT_RAD, SERVO_DEADZONE_RAW,
            self.low, self.high, self.joints, self.target, self.request, g.qpos])
        for _ in range(_INVERT_ITERS):
            self.torque()
            wp.launch(_invert, self.shape, inputs=[
                self.request, self.joints, self.dof, self.compliance, g.qfrc_bias, self.encoder, g.qpos])
        wp.launch(_limit, self.shape, inputs=[
            self.encoder, g.qpos, self.joints, self.bias, self.low, self.high,
            self.lo, self.hi, self.limit, self.raw, self.tick, self.history])
        self.torque()
        wp.launch(_profile, self.shape, inputs=[
            self.encoder, self.dof, self.compliance, g.qfrc_bias,
            self.dt, self.profile.v_max, self.profile.a_max, self.target,
            self.pos, self.vel, self.out])
