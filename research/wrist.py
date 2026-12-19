"""Batched wrist lift. One call advances one policy tick, including RGB.
Synchronous resets sample an arm/calibration bank and independent sponge poses.
"""
from pathlib import Path

import hydra
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from research.warp_drive import Drive
from research.warp_lift import contacts
from src.base_env import FIXED_JAW_NAMES, MOVING_JAW_NAMES, GRASP_MAX_DISTANCE_M


def config(overrides=()):
    with hydra.initialize_config_dir(config_dir=str(Path('conf').resolve()), version_base=None):
        return hydra.compose(config_name='config', overrides=['env=lift', *overrides])


@wp.kernel
def _snapshot(geoms: wp.array2d[wp.vec3], sites: wp.array2d[wp.vec3],
              cube: int, ee: int, out: wp.array2d[float]):
    w = wp.tid()
    xyz = geoms[w, cube]
    out[w, 0] = wp.length_sq(xyz-sites[w, ee])
    out[w, 1] = xyz[2]


def grasped(loads, distance_squared):
    load, face = loads.max(-1)
    opposed = ((face[..., 0] ^ 1) == face[..., 1]) & (load > 0).all(-1)
    return opposed & (distance_squared < GRASP_MAX_DISTANCE_M**2)


SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS


class Wrist:
    def __init__(self, cfg, evaluation=False):
        wp.set_device("cuda:0")
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        w = self.w = cfg.wrist
        assert cfg.lift_env.use_servo_profile
        self.height = cfg.lift_env.target_height
        self.n = n = w.worlds
        self.steps = cfg.lift_env.n_substeps
        spec = mujoco.MjSpec.from_file("so101/scene_lift.xml")
        spec.body("gripper").add_camera(name="wrist", pos=list(w.camera_pos),
                                         xyaxes=list(w.camera_axes), fovy=w.fovy)
        model = self.model = spec.compile()
        # Warp 4.2 uses primitive box-box contacts with this flag.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        self.m = mjw.put_model(model)
        self.m.opt.warn_overflow &= ~SOLVER_LIMITS
        self.d = d = mjw.make_data(model, nworld=n, nconmax=48, njmax=384)
        self.drive = drive = Drive(model, self.m, n, cfg.lift_env.action_scale, self.steps)
        self.rc = mjw.create_render_context(model, n, cam_active=["wrist"],
            cam_res=(w.size, w.size), render_rgb=True, render_depth=False,
            render_seg=False, enabled_geom_groups=[0, 2])
        self.image = wp.empty((n, w.size, w.size), dtype=wp.vec3)
        self.rgb = wp.to_torch(self.image)
        # Evaluation also audits every intervening physics step.
        self.audit = evaluation
        count = self.steps if evaluation else 1
        self.flag_buffer = wp.zeros((count, n), dtype=int)
        self.load_buffer = wp.zeros((count, n, 2, 6))
        self.poses = wp.empty((count, n, 2))
        self.ee_id = model.site("gripperframe").id
        jaw = np.full(model.ngeom, -1, np.int32)
        for i, names in enumerate([FIXED_JAW_NAMES, MOVING_JAW_NAMES]):
            for name in names:
                jaw[model.geom(name).id] = i
        self.jaw = wp.array(jaw, dtype=int)
        self.obj = model.geom("cube_geom").id
        self.floor = model.geom("floor").id
        self.base_z = float(model.geom_size[self.obj, 2])
        self.q = wp.to_torch(d.qpos)
        self.v = wp.to_torch(d.qvel)
        self.ee = wp.to_torch(d.site_xpos)[:, self.ee_id]
        c = int(model.joint("cube_joint").qposadr[0])
        self.sponge = self.q[:, c:c+7]
        self.cube_index = c
        self.xyz = self.sponge[:, :3]
        self.joints = wp.to_torch(drive.joints).long()
        self.dof = wp.to_torch(drive.dof).long()
        self.actions = wp.to_torch(drive.actions)
        self.target = wp.to_torch(drive.target)
        rng = np.random.default_rng(w.eval_seed if evaluation else w.seed)
        t = rng.uniform(size=(w.bank_size, 1))
        poses = (1-t)*np.array(w.arm_low) + t*np.array(w.arm_high)
        poses += rng.uniform(-1, 1, poses.shape)*np.array(w.arm_noise)
        raw = []
        for pose in poses:
            drive.limiter.reset(pose)
            raw.append(drive.limiter.previous_raw)
        self.bank = torch.tensor(np.column_stack([poses, raw]), device="cuda", dtype=torch.float32)
        self.origin = torch.tensor(list(w.arm_low), device="cuda")
        self.center = torch.tensor(list(w.cube_xy_yaw), device="cuda")
        self.noise = torch.tensor(list(w.cube_noise), device="cuda")
        self.reset()
        self._advance()
        with wp.ScopedCapture() as capture:
            self._advance()
        self.graph = capture.graph

    def render(self):
        mjw.fwd_kinematics(self.m, self.d)
        mjw.refit_bvh(self.m, self.d, self.rc)
        mjw.render(self.m, self.d, self.rc)
        mjw.get_rgb(self.rc, 0, self.image)

    def _advance(self):
        d = self.d
        self.drive.compute()
        self.flag_buffer.zero_()
        self.load_buffer.zero_()
        for k in range(self.steps):
            wp.copy(d.ctrl, self.drive.out[k])
            mjw.step(self.m, d)
            if self.audit or k == self.steps-1:
                c = d.contact
                i = k if self.audit else 0
                wp.launch(contacts, d.naconmax, inputs=[
                    d.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address, d.efc.force,
                    d.geom_xquat, self.jaw, self.obj, self.floor,
                    self.flag_buffer[i], self.load_buffer[i]])
                if self.audit:
                    wp.launch(_snapshot, self.n, inputs=[
                        d.geom_xpos, d.site_xpos, self.obj, self.ee_id, self.poses[i]])
        self.render()

    def reset(self):
        mjw.reset_data(self.m, self.d)
        index = torch.randint(len(self.bank), (self.n,), device="cuda")
        q, raw = self.bank[index].chunk(2, dim=1)
        self.q[:, self.joints] = q
        wp.to_torch(self.d.act).copy_(q)
        wp.to_torch(self.d.ctrl).copy_(q)
        self.drive.reset(q, raw)
        pose = self.center + self.noise*(2*torch.rand(self.n, 3, device="cuda")-1)
        self.xyz[:, :2] = pose[:, :2]
        self.xyz[:, 2] = self.base_z
        self.sponge[:, 3] = (pose[:, 2]*0.5).cos()
        self.sponge[:, 6] = (pose[:, 2]*0.5).sin()
        self.render()
        self.tick = 0
        self.streak = torch.zeros(self.n, device="cuda", dtype=torch.int)
        self.success = self.streak.bool()
        self.grasp = self.streak.bool()
        self.touch = self.streak.bool()
        self.free = self.streak.bool()
        self.overflow = self.streak.clone()

    def observe(self):
        q = self.q[:, self.joints]
        state = torch.cat([(q-self.origin)*4, self.v[:, self.dof]*0.25,
                           self.actions, (self.target.float()-q)*10], 1)
        info = torch.stack([self.grasp, self.touch, self.free, self.success,
                            self.streak/self.w.hold_ticks,
                            torch.full_like(self.streak, self.tick)/self.w.horizon], 1)
        privileged = torch.cat([state, (self.xyz-self.ee)*20, self.xyz*5,
                                self.sponge[:, 3:], info], 1)
        return state, privileged

    def step(self, action):
        self.actions.copy_(action.clamp(-1, 1))
        wp.capture_launch(self.graph)
        self.tick += 1
        self.overflow.bitwise_or_(wp.to_torch(self.d.overflow).int())
        flags = wp.to_torch(self.flag_buffer)[-1]
        dist2 = (self.xyz-self.ee).square().sum(1)
        self.touch = (flags & 3) != 0
        self.free = (flags & 4) == 0
        self.grasp = grasped(wp.to_torch(self.load_buffer)[-1], dist2)
        z = self.xyz[:, 2]
        high = self.grasp & self.free & (z >= self.height)
        self.streak = (self.streak+1)*high
        won = (self.streak >= self.w.hold_ticks) & ~self.success
        self.success = self.success | won
        r = self.w.reward
        reach = torch.exp(-dist2 / r.reach_width**2)
        lift = ((z-self.base_z)/(self.height-self.base_z)).clamp(0, 1)
        return (r.reach*reach + r.grip*self.grasp + r.lift*self.grasp*self.free*lift
                + r.success*won - r.effort*self.actions.square().sum(1))

    def substeps(self):
        assert self.audit
        flags = wp.to_torch(self.flag_buffer)
        dist2, z = wp.to_torch(self.poses).unbind(-1)
        grip = grasped(wp.to_torch(self.load_buffer), dist2)
        high = grip & ((flags & 4) == 0) & (z >= self.height)
        return (flags & 8) != 0, grip, high

    def check(self):
        flags = np.bitwise_or.reduce(self.overflow.cpu().numpy())
        if int(flags) & ~int(SOLVER_LIMITS):
            raise RuntimeError(f"Warp overflow {flags}")
        if not self.q.isfinite().all():
            raise FloatingPointError("Non-finite physics state")
