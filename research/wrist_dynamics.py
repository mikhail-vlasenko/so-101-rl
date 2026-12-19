"""Episode-constant motor and wrist payload variation for MuJoCo Warp.

The controller computes encoder compliance with nominal mass even when the
plant has a heavier camera. Only the six motor joints get new coefficients.
The passive gear-play joints and the free sponge keep their original values.
"""

from dataclasses import replace

import mujoco_warp as mjw
import torch
import warp as wp

from research.wrist_table import mounted


def dynamics_batches(w):
    # Older saved policies predate the optional dynamics distribution.
    if "dynamics" not in w or w.dynamics.scale == 0:
        return {}
    cfg = w.dynamics
    widths = (cfg.stiffness, cfg.damping, cfg.friction, cfg.payload)
    if not 0 < cfg.scale <= 1 or not all(0 <= width < 1 for width in widths):
        raise ValueError("Expected dynamics scale in [0,1] and fractional widths in [0,1)")
    n = w.worlds
    sizes = dict(actuator_gainprm=n, actuator_biasprm=n, dof_damping=n, dof_frictionloss=n)
    if mounted(w) and cfg.payload:
        sizes.update(body_mass=n, body_inertia=n, body_subtreemass=n, body_invweight0=n,
                     dof_invweight0=n, actuator_acc0=n, cam_poscom0=n, light_poscom0=n)
    return sizes


class Dynamics:
    def __init__(self, env):
        self.cfg = env.w.dynamics
        self.generator = torch.Generator(device="cuda")
        self.seed(env.w.seed)
        m = env.m
        self.gain = wp.to_torch(m.actuator_gainprm)
        self.bias = wp.to_torch(m.actuator_biasprm)
        self.damping = wp.to_torch(m.dof_damping)
        self.friction = wp.to_torch(m.dof_frictionloss)
        self.kp = self.gain[0, :, 0].clone()
        self.kv = -self.bias[0, :, 2]
        self.nominal_damping = self.damping[0].clone()
        self.nominal_friction = self.friction[0].clone()
        self.controller = m
        self.payload = None
        if mounted(env.w) and self.cfg.payload:
            self.payload = env.model.body("wrist_payload").id
            self.mass = wp.to_torch(m.body_mass)[:, self.payload]
            self.inertia = wp.to_torch(m.body_inertia)[:, self.payload]
            self.nominal_mass = self.mass[0].clone()
            self.nominal_inertia = self.inertia[0].clone()
            # Drive.torque uses kinematics and inverse dynamics. Its model
            # shares geometry but must never read the sampled payload.
            self.controller = replace(m, body_mass=wp.clone(m.body_mass),
                                      body_inertia=wp.clone(m.body_inertia),
                                      body_subtreemass=wp.clone(m.body_subtreemass))

    def seed(self, seed):
        self.generator.manual_seed(seed ^ 0x44524956)

    def reset(self, env, strength):
        cfg = self.cfg
        scale = cfg.scale * strength
        noise = torch.empty((3, env.n, env.model.nu), device="cuda")
        noise.uniform_(-scale, scale, generator=self.generator)
        kp = self.kp * (1 + cfg.stiffness * noise[0])
        damping = 1 + cfg.damping * noise[1]
        self.gain[:, :, 0] = kp
        self.bias[:, :, 1] = -kp
        self.bias[:, :, 2] = -self.kv * damping
        self.damping[:, env.dof] = self.nominal_damping[env.dof] * damping
        self.friction[:, env.dof] = self.nominal_friction[env.dof] * (1 + cfg.friction * noise[2])
        if self.payload is not None:
            factor = torch.empty(env.n, device="cuda").uniform_(-scale, scale, generator=self.generator)
            factor = 1 + cfg.payload * factor
            self.mass.copy_(self.nominal_mass * factor)
            self.inertia.copy_(self.nominal_inertia * factor[:, None])
            mjw.set_const(env.m, env.d, restore=False)
