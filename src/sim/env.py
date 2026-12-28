"""Batched lift. One call advances one policy tick, including RGB.
Synchronous resets sample an arm/calibration bank and independent sponge poses.
"""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.math import quat_to_mat

from src.tasks import drawer, lift, sponge_machine
from src.sim.drive import Drive
from src.sim.contacts import contacts, grasped, OUTER_JAW, PULL_BAR, TRAY, TRAY_WALL
from src.sim.reset import Workspace
from src.sim.sensors import SceneLighting, SensorNoise
from src.sim.dynamics import Dynamics, dynamics_batches
from src.sim.desk import Desk, add_props, enabled
from src.sim.latency import Latency
from src.sim.scene import mounted, lift_scene
from src.sim.geometry import FIXED_JAW_NAMES, FOREIGN_CONTACT, MOVING_JAW_NAMES, SUPPORT_CONTACT

ANGLE_SCALE = 4.
ERROR_SCALE = 10.


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


@wp.kernel
def _snapshot(geoms: wp.array2d[wp.vec3], sites: wp.array2d[wp.vec3],
              targets: wp.array[int], ee: int, out: wp.array2d[float]):
    w = wp.tid()
    xyz = geoms[w, targets[w]]
    out[w, 0] = wp.length_sq(xyz-sites[w, ee])
    out[w, 1] = xyz[2]


SOLVER_LIMITS = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
CONSTRAINT_ROWS = 768


class ConstraintOverflow(RuntimeError):
    """At least one world exceeded its per-step constraint allocation."""

    def __init__(self, flags, worlds):
        self.flags = flags
        self.worlds = worlds
        super().__init__(f"Warp constraint overflow in {len(worlds)} worlds (flags {flags})")


@wp.kernel
def _alignment(body: wp.array2d[wp.quat], geoms: wp.array2d[wp.quat],
               sites: wp.array2d[wp.vec3], centers: wp.array2d[wp.vec3],
               sizes: wp.array2d[wp.vec3], gripper: int, ee: int, targets: wp.array[int],
               labels: wp.array2d[float]):
    """Gripper-local center, box extents and closest face normal to the jaw axis."""
    i = wp.tid()
    cube = targets[i]
    local = wp.transpose(quat_to_mat(body[i, gripper]))
    offset = local @ (centers[i, cube]-sites[i, ee])
    axes = local @ quat_to_mat(geoms[i, cube])
    side = int(0)
    for j in range(3):
        labels[i, j] = wp.clamp(offset[j] / 0.025, -3.0, 3.0)
        labels[i, j+3] = wp.dot(wp.abs(axes[j]), sizes[i, cube]) / 0.01 - 2.0
        if wp.abs(axes[0, j]) > wp.abs(axes[0, side]):
            side = j
    labels[i, 6] = 2.0 * axes[1, side] * wp.sign(axes[0, side])
    labels[i, 7] = 2.0 * axes[2, side] * wp.sign(axes[0, side])


class LiftEnv:
    def __init__(self, cfg, evaluation=False, *, render_depth=False, scene=None):
        wp.set_device("cuda:0")
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        w = self.w = cfg.lift
        sorting = "sort" in w
        self.randomization = 0. if sponge_machine.enabled(w) or sorting else 1.
        self.height = cfg.lift_env.target_height
        self.lift_steps = cfg.lift_env.max_steps
        self.n = n = w.worlds
        self.steps = cfg.lift_env.n_substeps
        if scene is None:
            scene = lift_scene(w)
        if not evaluation and enabled(w) and w.hiwonder.raised_probability:
            if not 0 < w.hiwonder.raised_probability <= 1:
                raise ValueError("Invalid raised object probability")
            add_props(scene)
        model = self.model = scene.compile()
        # Warp 4.2 uses primitive box-box contacts with this flag.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        is_drawer = drawer.enabled(w)
        if is_drawer and (w.curriculum.enabled or w.episode_ticks is None):
            raise ValueError("Use recipe=drawer with unassisted workspace lift settings")
        use_desk = enabled(w)
        if use_desk and not (mounted(w) and w.checker.enabled and w.hiwonder.samples >= 1):
            raise ValueError("HiWonder needs the mounted workspace, checker and positive sampling rate")
        sizes = {"geom_size": n, "geom_aabb": n, "geom_rbound": n, "site_pos": n}
        if mounted(w):
            sizes.update(geom_pos=n, mat_rgba=n, light_dir=n, light_diffuse=n)
        if use_desk or sorting:
            sizes.update(geom_rgba=n)
        if w.dr.scale < 0:
            raise ValueError("Negative DR scale")
        if w.dr.scale:
            sizes.update(cam_pos=n, cam_quat=n)
        dynamics = dynamics_batches(w)
        sizes.update(dynamics)
        self.m = mjw.put_model(model, batch_sizes=sizes)
        self.m.opt.warn_overflow &= ~SOLVER_LIMITS
        self.d = d = mjw.make_data(model, nworld=n, nconmax=48, njmax=CONSTRAINT_ROWS)
        self.dynamics = Dynamics(self) if dynamics else None
        controller = self.dynamics.controller if self.dynamics else self.m
        self.drive = drive = Drive(model, controller, n, cfg.lift_env.action_scale, self.steps)
        self.latency = Latency(self) if w.latency.enabled else None
        self.applied = self.latency.applied if self.latency else drive.out
        side = w.size*w.hiwonder.samples if use_desk else w.size
        self.rc = mjw.create_render_context(model, n, cam_active=["wrist"],
            cam_res=(side, side), render_rgb=True, render_depth=render_depth,
            render_seg=True, enabled_geom_groups=[0, 2])
        self.image = wp.empty((n, w.size, w.size), dtype=wp.vec3)
        self.rendered = wp.to_torch(self.image)
        self.noise_model = SensorNoise(self) if w.dr.scale else None
        self.lighting = SceneLighting(self) if mounted(w) and not sorting else None
        if w.reward.table < 0 or w.reward.table_per_n < 0:
            raise ValueError("Table costs must be nonnegative")
        self.audit = evaluation
        self.terminate = not evaluation and w.episode_ticks is not None
        self.tick_cost = lift.dense_ceiling(w.reward) if self.terminate else 0.
        self.limit = w.episode_ticks if self.terminate or is_drawer or sorting or sponge_machine.enabled(w) else w.horizon
        self.required = w.hold_ticks * (self.steps if self.terminate or is_drawer or sorting else 1)
        self.flag_buffer = wp.zeros((self.steps, n), dtype=int)
        self.load_buffer = wp.zeros((self.steps, n, 2, 6))
        self.table_buffer = wp.zeros((self.steps, n))
        self.poses = wp.empty((self.steps, n, 2)) if evaluation or self.terminate else None
        self.ee_id = model.site("gripperframe").id
        self.gripper_id = model.body("gripper").id
        jaw = np.full(model.ngeom, -1, np.int32)
        for i, names in enumerate([FIXED_JAW_NAMES, MOVING_JAW_NAMES]):
            for name in names:
                jaw[model.geom(name).id] = i
        for name in ("gripper", "moving_jaw_so101_v1"):
            jaw[(model.geom_bodyid == model.body(name).id) & (jaw == -1)] = OUTER_JAW
        self.obj = model.geom("cube_geom").id
        # The captured physics graph keeps this address. Change its contents
        # at reset so contact loads, geometry labels and hold checks agree.
        self.targets = wp.full(n, self.obj, dtype=int)
        self.floor = model.geom("floor").id
        self.half = wp.to_torch(self.m.geom_size)[:, self.obj].expand(n, -1)
        self.base_z = self.half[:, 2]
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
        self.raw = wp.to_torch(drive.raw)
        self.raw_low = wp.to_torch(drive.lo)
        self.raw_high = wp.to_torch(drive.hi)
        self.drawer = drawer.Drawer(self) if is_drawer else None
        if self.drawer:
            jaw[self.drawer.handle] = PULL_BAR
            jaw[self.drawer.support] = TRAY
        self.machine = sponge_machine.Machine(self) if sponge_machine.enabled(w) else None
        if self.machine:
            self.required = w.machine.settle_ticks
            # All machine lanes share one base and one set of rigid partitions.
            jaw[model.geom_bodyid == model.geom_bodyid[self.machine.support]] = TRAY_WALL
            jaw[self.machine.support] = TRAY
        self.sort = None
        if sorting:
            from src.workbench.sort import Sort
            self.sort = Sort(self, jaw, TRAY, TRAY_WALL)
        self.controls = self.sort.controls if sorting else None
        self.jaw = wp.array(jaw, dtype=int)
        rng = np.random.default_rng(w.eval_seed if evaluation else w.seed)
        self.workspace = Workspace(self, rng)
        self.desk = Desk(self) if use_desk else None
        self.easy_count = 0
        self.bank = self._pose_bank(self.workspace.poses)
        if not evaluation and w.curriculum.enabled and w.curriculum.easy_start_updates:
            low, high = w.curriculum.approach_range
            noise = w.curriculum.approach_noise
            if not 0 <= low < high or len(noise) != 3 or min(noise) < 0:
                raise ValueError("Invalid approach range or sponge jitter")
            t = rng.uniform(low, high, size=(w.bank_size, 1))
            poses = (1-t)*np.array(w.arm_low) + t*np.array(w.arm_high)
            poses += rng.uniform(-1, 1, poses.shape)*np.array(w.arm_noise)
            maps = drive.limiter.jm
            if (poses < maps.xml_low()).any() or (poses > maps.xml_high()).any():
                raise ValueError("Wrist approach leaves the motor joint range")
            self.center = torch.tensor(list(w.cube_xy_yaw), device="cuda")
            self.noise = torch.tensor(list(noise), device="cuda")
            self.close_bank = self._pose_bank(poses)
        self.origin = torch.tensor(list(w.arm_low), device="cuda")
        self.reset()
        self._advance()
        with wp.ScopedCapture() as capture:
            self._advance()
        self.graph = capture.graph

    def _pose_bank(self, poses):
        raw = []
        for pose in poses:
            self.drive.limiter.reset(pose)
            raw.append(self.drive.limiter.previous_raw)
        return torch.tensor(np.column_stack([poses, raw]), device="cuda", dtype=torch.float32)

    def close_starts(self, n):
        index = torch.randint(len(self.close_bank), (n,), device="cuda")
        pose = self.center + self.noise*(2*torch.rand(n, 3, device="cuda")-1)
        yaw = pose[:, 2]*0.5
        zero = torch.zeros_like(yaw)
        quaternion = torch.stack([yaw.cos(), zero, zero, yaw.sin()], 1)
        return self.close_bank[index], pose[:, :2], quaternion

    @property
    def rgb(self):
        return self.delivered if self.noise_model or self.latency else self.rendered

    def render(self):
        self._render_pose(self.d)

    def _render_pose(self, data):
        mjw.fwd_kinematics(self.m, data)
        self._render_geometry(data)

    def _render_geometry(self, data):
        if self.controls:
            from src.workbench.interactions import indicator
            wp.launch(indicator, self.n, inputs=[data.qpos, self.m.geom_rgba,
                                                self.controls.pos, self.controls.light])
        mjw.refit_bvh(self.m, data, self.rc)
        mjw.render(self.m, data, self.rc)
        if self.desk:
            self.desk.resolve(self, data)
        else:
            mjw.get_rgb(self.rc, 0, self.image)

    def _advance(self):
        d = self.d
        self.drive.compute()
        if self.latency:
            self.latency.begin(self)
        self.flag_buffer.zero_()
        self.load_buffer.zero_()
        self.table_buffer.zero_()
        for k in range(self.steps):
            wp.copy(d.ctrl, self.applied[k])
            if self.controls:
                from src.workbench.interactions import detent
                c = self.controls
                wp.launch(detent, self.n, inputs=[d.qpos, d.qfrc_applied, c.pos, c.dof, c.weight])
            mjw.step(self.m, d)
            if self.latency:
                self.latency.record(self, k)
            c = d.contact
            wp.launch(contacts, d.naconmax, inputs=[
                d.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address, d.efc.force,
                d.geom_xquat, self.jaw, self.targets, self.floor,
                self.flag_buffer[k], self.load_buffer[k], self.table_buffer[k]])
            if self.poses is not None:
                wp.launch(_snapshot, self.n, inputs=[
                    d.geom_xpos, d.site_xpos, self.targets, self.ee_id, self.poses[k]])
        if self.latency:
            mjw.fwd_kinematics(self.m, d)
            self.latency.expose()
            self._render_pose(self.latency.camera)
        else:
            self.render()

    def reset(self):
        mjw.reset_data(self.m, self.d)
        if self.drawer:
            self.drawer.reset()
        if self.dynamics:
            self.dynamics.reset(self, self.randomization)
        if self.desk:
            self.desk.reset(self.randomization)
        if self.lighting:
            self.lighting.reset(self.randomization)
        if self.noise_model:
            self.noise_model.reset(self)
        if self.machine:
            self.machine.reset(self)
        if self.sort:
            self.sort.reset(self)
        q, raw = self.workspace.place(self)
        wp.to_torch(self.d.act).copy_(q)
        wp.to_torch(self.d.ctrl).copy_(q)
        self.drive.reset(q, raw)
        if self.latency:
            self.latency.reset(self, q)
        self.capture_image()
        self.tick = 0
        self.streak = torch.zeros(self.n, device="cuda", dtype=torch.int)
        self.success = self.streak.bool()
        self.grasp = self.streak.bool()
        self.touch = self.streak.bool()
        self.table_contact = self.streak.bool()
        self.table_peak_n = torch.zeros_like(self.xyz[:, 2])
        self.free = self.streak.bool()
        self.overflow = self.streak.clone()

    def capture_image(self, *, allow_drop=False):
        if self.desk:
            self.desk.expose(self, self.latency.dropped if allow_drop and self.latency else None)
        image = self.noise_model.image(self.rendered) if self.noise_model else self.rendered
        if self.latency and allow_drop:
            self.delivered = torch.where(self.latency.dropped[:, None, None, None], self.delivered, image)
        elif self.latency or self.noise_model:
            self.delivered = image.clone() if self.latency and not self.noise_model else image

    def alignment(self):
        labels = wp.empty((self.n, 8))
        wp.launch(_alignment, self.n, inputs=[
            self.d.xquat, self.d.geom_xquat, self.d.site_xpos, self.d.geom_xpos,
            self.m.geom_size, self.gripper_id, self.ee_id, self.targets, labels])
        return wp.to_torch(labels)

    def observe(self):
        if self.latency:
            q, velocity = self.latency.read(self)
        else:
            q = self.q[:, self.joints]
            velocity = self.v[:, self.dof]
        if self.noise_model:
            q = q + self.noise_model.bias + self.noise_model.error
            velocity = velocity + self.noise_model.velocity_error
        state = torch.cat([(q-self.origin)*ANGLE_SCALE, velocity*0.25,
                           self.actions, (self.target.float()-q)*ERROR_SCALE], 1)
        if self.sort:
            state = torch.cat([state, self.sort.command], 1)
        info = torch.stack([self.grasp, self.touch, self.free, self.success,
                            self.streak/self.required], 1)
        xyz = self.xyz
        if self.machine:
            xyz = torch.where(self.machine.wait[:, None] > 0, self.machine.center, xyz)
        privileged = torch.cat([state, (xyz-self.ee)*20, xyz*5,
                                self.sponge[:, 3:], info], 1)
        if self.sort:
            privileged = torch.cat([privileged, self.sort.privileged()], 1)
        if self.drawer:
            privileged = torch.cat([privileged, self.drawer.privileged()], 1)
        if self.machine:
            privileged = torch.cat([privileged, self.machine.privileged()], 1)
        if not self.sort:
            labels = self.alignment()
            if self.machine:
                labels.masked_fill_(self.machine.wait[:, None] > 0, 0.)
            privileged = torch.cat([privileged, labels], 1)
        return state, privileged

    def physics_state(self):
        """Clean, noise-free simulator physics state for training-only curiosity.

        Excludes encoder noise, latency jitter and task-judge flags so RND
        never chases sensor noise or reads success counters.
        """
        q = self.q[:, self.joints]
        v = self.v[:, self.dof]
        xyz = self.xyz
        if self.machine:
            xyz = torch.where(self.machine.wait[:, None] > 0, self.machine.center, xyz)
        parts = [(q-self.origin)*ANGLE_SCALE, v*0.25, self.ee*5]
        # Pair selection depends on the command and chain stage. Only expose
        # the fixed physical order from Sort in multi-object scenes.
        if not (self.sort and self.sort.pair):
            parts.extend([(xyz-self.ee)*20, xyz*5, self.sponge[:, 3:]])
        if self.drawer:
            parts.append(torch.stack([self.drawer.position/self.drawer.travel, self.drawer.velocity], 1))
        if self.sort:
            extra = self.sort.physics_state()
            if extra is not None:
                parts.append(extra)
        if self.machine:
            parts.append(self.machine.privileged())
        return torch.cat(parts, 1)

    @property
    def done_target(self):
        """Causal completion supervision target at the current observation.

        Positive starting from the first completed hold tick on lift/drawer
        (and the active goal's first hold/settle tick on sort/chains), dropping
        back to False if lost or after a mid-episode prompt switch.
        """
        if self.sort:
            return self.sort.done_target(self)
        if self.machine:
            return self.machine.success
        unit = self.required // self.w.hold_ticks
        return self.streak >= unit

    @property
    def done(self):
        if self.sort:
            return self.sort.done
        return self.machine.done if self.machine else self.success

    def step(self, action):
        before_xy = None if self.machine or self.sort else lift.slide_origin(self)
        self.actions.copy_(action.clamp(-1, 1))
        if self.latency:
            self.latency.sample()
        wp.capture_launch(self.graph)
        if self.sort and self.sort.pair:
            self.sort.pair.refresh(self)
        if self.noise_model:
            self.noise_model.advance()
        self.capture_image(allow_drop=True)
        self.tick += 1
        self.overflow.bitwise_or_(wp.to_torch(self.d.overflow).int())
        history = wp.to_torch(self.flag_buffer)
        if self.drawer:
            self.drawer.update(history)
        self.table_contact = ((history & 16) != 0).any(0)
        self.table_peak_n = wp.to_torch(self.table_buffer).amax(0)
        flags = history[-1]
        dist2 = (self.xyz-self.ee).square().sum(1)
        self.touch = (flags & 3) != 0
        self.free = (flags & SUPPORT_CONTACT) == 0
        self.grasp = grasped(wp.to_torch(self.load_buffer)[-1], dist2)
        if self.machine:
            return self.machine.step(self, history)
        if self.sort:
            return self.sort.step(self, history)
        return lift.step(self, dist2, before_xy)

    def substeps(self):
        assert self.poses is not None
        flags = wp.to_torch(self.flag_buffer)
        dist2, z = wp.to_torch(self.poses).unbind(-1)
        grip = grasped(wp.to_torch(self.load_buffer), dist2)
        high = lift.high_grasp(self, grip, (flags & SUPPORT_CONTACT) == 0, z)
        return (flags & FOREIGN_CONTACT) != 0, grip, high

    @property
    def joint_limited(self):
        return (self.raw <= self.raw_low) | (self.raw >= self.raw_high)

    @property
    def table_impulse_ns(self):
        return wp.to_torch(self.table_buffer).sum(0)*self.model.opt.timestep

    def check(self):
        per_world = self.overflow.cpu().numpy()
        flags = int(np.bitwise_or.reduce(per_world))
        errors = flags & ~int(SOLVER_LIMITS)
        if errors == int(mjw.OverflowType.NEFC):
            raise ConstraintOverflow(flags, np.flatnonzero(per_world & errors).tolist())
        if errors:
            raise RuntimeError(f"Warp overflow {flags}")
        if not self.q.isfinite().all():
            raise FloatingPointError("Non-finite physics state")
