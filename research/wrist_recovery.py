"""A motor-feedback wrapper for uninterrupted lift episodes.

An empty closure triggers a short reopening motion. When tracking error
suggests a loaded grasp and the estimated gripper is high, stop moving.
All requests still go through the servo limiter and profile. Each rollout
must create a fresh wrapper to clear its per-world timers.
"""
import mujoco_warp as mjw
import torch
import warp as wp

from research.wrist import ANGLE_SCALE, ERROR_SCALE


class Recovery:
    def __init__(self, net, env):
        self.net = net
        self.origin = env.origin
        self.cfg = cfg = env.w.recovery
        self.scale = env.drive.scale
        self.remaining = torch.zeros(env.n, device=self.origin.device, dtype=torch.int)
        self.holding = self.remaining.bool()
        self.attempts = torch.zeros_like(self.remaining)
        self.action = self.origin.new_tensor(list(cfg.reopen_action))
        if self.action.shape != self.origin.shape or self.action.abs().max() > 1:
            raise ValueError("Recovery requires one bounded delta per joint")
        # A separate FK scratch buffer receives only measured motor angles.
        self.model = env.m
        self.joints = env.joints
        self.ee_id = env.ee_id
        self.fk = mjw.make_data(env.model, nworld=env.n, nconmax=0, njmax=0)

    def mean(self, rgb, state):
        act = self.net.mean(rgb, state)
        angles = state[:, :6]/ANGLE_SCALE+self.origin
        retry = (angles[:, -1] < self.cfg.empty_rad) & (self.remaining == 0)
        self.attempts += retry
        self.remaining = torch.where(retry, self.cfg.reopen_ticks, self.remaining)
        opening = self.remaining > 0
        self.remaining = (self.remaining-1).clamp_min(0)
        wp.to_torch(self.fk.qpos)[:, self.joints] = angles
        mjw.fwd_kinematics(self.model, self.fk)
        height = wp.to_torch(self.fk.site_xpos)[:, self.ee_id, 2]
        error = -state[:, -1]/ERROR_SCALE
        blocked = error > self.cfg.loaded_error_rad
        self.holding |= blocked & (height > self.cfg.hold_height_m)
        self.holding &= ~opening
        hold = torch.zeros_like(act)
        hold[:, -1] = ((error-self.cfg.hold_error_rad)*self.cfg.hold_gain/self.scale).clamp(-1, 1)
        act = torch.where(self.holding[:, None], hold, act)
        return torch.where(opening[:, None], self.action, act)
