"""One Cartesian command per simulated policy tick, with no hardware I/O.

The observer looks along +Y, so screen right is +X. Use the gripper site
for position, wrist flex for pitch and axial twist for roll. A SO-101 has
no independent yaw. Position takes priority over attitude at joint limits.
"""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from src.control.robot_spec import EE_SITE_NAME
from src.control.servo_profile import ServoProfile
from src.control.servo_target import ServoTargetLimiter

from .scoring import Monitor


@dataclass(frozen=True)
class Command:
    right: float = 0.
    forward: float = 0.
    up: float = 0.
    roll: float = 0.
    pitch: float = 0.
    grip: float = 0.  # positive opens
    vertical: bool = False
    fine: bool = False


class Teleop:
    def __init__(self, world, goal, cfg):
        self.world = world
        self.monitor = Monitor(world, goal, cfg)
        m = world.model
        self.limiter = ServoTargetLimiter(m, cfg.lift_env.action_scale)
        self.profile = ServoProfile(m.nu)
        self.nsteps = cfg.lift_env.n_substeps
        self.dt = self.nsteps*m.opt.timestep
        self.joints = self.limiter.jm.qposadr()
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.fk = mujoco.MjData(m)
        self.reference = world.data.qpos[self.joints].copy()
        self.profile.reset(self.reference)
        self.limiter.reset(self.reference)
        # Integrate fractional input through the raw servo dead zone.
        self.desired = self.reference.copy()
        self.score = 0.
        self.success = False

    def _delta(self, cmd):
        m, d = self.world.model, self.fk
        d.qpos[self.joints] = self.desired
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        linear, angular = np.zeros((2, 3, m.nv))
        mujoco.mj_jacSite(m, d, linear, angular, m.site(EE_SITE_NAME).id)
        flex = d.joint("wrist_flex").xaxis
        axis = d.joint("wrist_roll").xaxis
        # Treat one radian of attitude error like 45 mm of position error.
        weight = .045
        jac = np.vstack((linear, weight*(flex @ angular), weight*(axis @ angular)))[:, self.dofs[:5]]
        speed = .25 if cmd.fine else 1.
        translation = np.array([cmd.right, cmd.forward, cmd.up], dtype=float)
        translation *= .105*speed*self.dt/max(1., np.linalg.norm(translation))
        tilt = cmd.pitch
        if cmd.vertical:
            # Positive flex turns the gripper's +Z axis toward world up.
            error = np.arctan2(np.cross(axis, [0., 0., 1.]) @ flex, axis[2])
            tilt = np.clip(error/(speed*self.dt), -1., 1.)
        request = np.r_[translation, weight*speed*self.dt*np.array([tilt, cmd.roll])]
        # Pure rotation should slow down at a stop instead of turning a
        # sustained tilt request into a translation across the table.
        if not translation.any():
            jac[:3] *= 20.
        # Damping regularizes singular poses. Active bounds let the other
        # joints keep moving when one joint runs out of travel.
        limit = self.limiter.action_scale
        lo = np.maximum(self.limiter.low-self.desired, -limit)
        hi = np.minimum(self.limiter.high-self.desired, limit)
        fit = lsq_linear(np.vstack((jac, .009*np.eye(5))), np.r_[request, np.zeros(5)],
                         bounds=(lo[:5], hi[:5]), method="bvls")
        if not fit.success:
            raise RuntimeError(f"Workbench IK failed: {fit.message}")
        return np.r_[fit.x, np.clip(cmd.grip*speed*limit, lo[5], hi[5])]

    def step(self, cmd: Command):
        if self.success:
            return
        m, d = self.world.model, self.world.data
        delta = self._delta(cmd)
        # End a push promptly on reversal. A small jaw lead allows a pinch
        # without winding up a large close command against an object.
        lead = np.array([.16, .16, .16, .16, .16, .09])
        error = d.qpos[self.joints]-self.desired
        self.desired += np.clip(delta, np.minimum(error-lead, 0), np.maximum(error+lead, 0))
        action = (self.desired-self.reference)/self.limiter.action_scale
        _, self.reference, commands = self.limiter.policy_tick(
            self.reference, action, [], self.profile, self.nsteps)
        for target in commands:
            d.ctrl[:] = target
            mujoco.mj_step(m, d)
            result = self.monitor.step()
            self.score += result.reward
            self.success = result.success
            if self.success:
                break
        mujoco.mj_forward(m, d)
