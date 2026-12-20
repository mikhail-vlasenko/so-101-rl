"""GPU timing model for the wrist loop.

The camera uses one historical pose per world, rounded to the nearest
physics sample. Encoders and the transmitted motor profile are interpolated
between samples. Pre-episode history is stationary at reset.
"""
import mujoco_warp as mjw
import torch
import warp as wp


@wp.kernel
def _delay_profile(previous: wp.array3d[float], current: wp.array3d[float],
                   lag: wp.array[float], applied: wp.array3d[float]):
    k, i, j = wp.tid()
    t = float(k) - lag[i]
    a = int(wp.floor(t))
    b = wp.min(a+1, current.shape[0]-1)
    if a < 0:
        x = previous[previous.shape[0]+a, i, j]
    else:
        x = current[a, i, j]
    if b < 0:
        y = previous[previous.shape[0]+b, i, j]
    else:
        y = current[b, i, j]
    applied[k, i, j] = wp.lerp(x, y, t-float(a))


@wp.kernel
def _expose(history: wp.array3d[float], age: wp.array[int], pose: wp.array2d[float]):
    i, j = wp.tid()
    pose[i, j] = history[history.shape[0]-1-age[i], i, j]


class Latency:
    def __init__(self, env):
        self.cfg = c = env.w.latency
        self.steps = env.steps
        self.dt_ms = 1000*env.model.opt.timestep
        self.n = env.n
        period = self.steps*self.dt_ms
        for limits, bound in [(c.camera_ms, 2*period-self.dt_ms), (c.encoder_ms, period),
                              (c.command_ms, period)]:
            lo, hi = limits
            if not 0 <= lo <= hi <= bound:
                raise ValueError(f"Invalid wrist latency range {limits} for {bound} ms buffer")
        if not 0 <= c.drop_probability <= 1 or c.camera_ms[1]-c.camera_ms[0] >= period:
            raise ValueError("Invalid drop rate or camera jitter spanning a control interval")
        self.generator = torch.Generator(device="cuda")
        self.seed(env.w.seed)
        self.worlds = torch.arange(self.n, device="cuda")
        self.camera = mjw.make_data(env.model, nworld=self.n, nconmax=0, njmax=0)
        self.q = wp.empty((2*self.steps, *env.d.qpos.shape))
        self.v = wp.empty((self.steps+1, *env.d.qvel.shape))
        self.previous = wp.empty_like(env.drive.out)
        self.applied = wp.empty_like(env.drive.out)
        # These tensors are referenced by a CUDA graph. Their addresses must stay fixed.
        self.command = torch.empty(self.n, device="cuda")
        self.age = torch.empty(self.n, device="cuda", dtype=torch.int32)

    def seed(self, seed):
        self.generator.manual_seed(seed ^ 0x57495253)

    def _uniform(self):
        return torch.rand(self.n, device="cuda", generator=self.generator)

    def _lag(self, limits):
        lo, hi = limits
        return (lo+(hi-lo)*self._uniform()) / self.dt_ms

    def reset(self, env, motors):
        wp.to_torch(self.q).copy_(env.q)
        wp.to_torch(self.v).copy_(env.v)
        wp.to_torch(self.previous).copy_(motors)
        self.command.copy_(self._lag(self.cfg.command_ms))
        self.age.zero_()
        self.dropped = torch.zeros(self.n, dtype=torch.bool, device="cuda")
        self.encoder = torch.zeros_like(self.command)

    def sample(self):
        self.age.copy_(self._lag(self.cfg.camera_ms).round())
        self.encoder = self._lag(self.cfg.encoder_ms)
        self.dropped = self._uniform() < self.cfg.drop_probability

    def begin(self, env):
        wp.launch(_delay_profile, self.applied.shape, inputs=[
            self.previous, env.drive.out, wp.from_torch(self.command), self.applied])
        wp.copy(self.previous, env.drive.out)
        for i in range(self.steps):
            wp.copy(self.q[i], self.q[i+self.steps])
        wp.copy(self.v[0], env.d.qvel)

    def record(self, env, k):
        wp.copy(self.q[self.steps+k], env.d.qpos)
        wp.copy(self.v[k+1], env.d.qvel)

    def expose(self):
        wp.launch(_expose, self.camera.qpos.shape, inputs=[
            self.q, wp.from_torch(self.age), self.camera.qpos])

    def read(self, env):
        a = self.encoder.floor().long()
        b = (a+1).clamp_max(self.steps)
        weight = (self.encoder-a)[:, None]
        q = wp.to_torch(self.q)
        v = wp.to_torch(self.v)
        pose = torch.lerp(q[-1-a, self.worlds], q[-1-b, self.worlds], weight)
        velocity = torch.lerp(v[-1-a, self.worlds], v[-1-b, self.worlds], weight)
        return pose[:, env.joints], velocity[:, env.dof]
