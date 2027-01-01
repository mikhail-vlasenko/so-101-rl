"""Placement and target binding for multi-object Workbench scenes."""
import mujoco
import torch
import warp as wp

from src.sim.contacts import LOOSE_OBJECT
from src.policy.workbench_spec import resolve_workbench
from src.workbench.world import TRAYS, contact_frames, half_size, object_geoms


class Objects:
    def __init__(self, env, jaw, sponge_velocity):
        c = env.w.sort
        spec = resolve_workbench(c)
        self.expanded = spec.uses_bank
        self.names = spec.objects
        self.poses = [env.sponge]
        self.velocities = [sponge_velocity]
        self.ids = [env.obj]
        for name in self.names[1:]:
            joint = env.model.joint(name+"_joint")
            q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
            self.poses.append(env.q[:, q:q+7])
            self.velocities.append(env.v[:, v:v+6])
            self.ids.append(env.model.geom(name).id)
        self.sponge, self.brick = self.poses[:2]
        self.parts = [object_geoms(env.model, name) for name in self.names]
        for parts in self.parts:
            jaw[list(parts)] = LOOSE_OBJECT
        self.frames = None
        self.rows = torch.arange(env.n, device=env.q.device)
        self.geom_ids = self.rows.new_tensor(self.ids)
        needs_frames = any(
            len(parts) > 1 or env.model.geom_type[parts[0]] == mujoco.mjtGeom.mjGEOM_MESH
            for parts in self.parts
        )
        if needs_frames or self.expanded:
            self.frames = wp.array(contact_frames(env.model, self.names), dtype=wp.vec3i)
            sizes = env.q.new_tensor([half_size(env.model, n).tolist() for n in self.names])
            self.sizes = sizes.expand(env.n, -1, -1)
        else:
            self.sizes = wp.to_torch(env.m.geom_size)[:, self.geom_ids]
        self.wrong_height = c.wrong_height
        if not self.sizes[0, :, 2].max() < self.wrong_height < env.height:
            raise ValueError("Wrong-object height must distinguish rest from a pickup")
        if self.expanded:
            from src.workbench.layouts import candidates
            if env.w.curriculum.enabled or any(c.xy_jitter) or c.yaw_jitter:
                raise ValueError("Use the tabletop bank without jitter or isolation")
            bank = tuple(candidates(env.model, self.names))
            self.available = torch.tensor([entry.active for entry in bank], device=env.q.device)
            if not torch.equal(self.available[::2], self.available[1::2]) or not self.available.any(0).all():
                raise ValueError("Every tabletop object needs a matched near/far layout pair")
            if spec.has_stack:
                co = self.available[::2].float().T @ self.available[::2].float()
                if not (co > 0).all():
                    raise ValueError("Every stack object pair must co-occur in the layout bank")
            self.layouts = env.q.new_tensor([entry.poses for entry in bank])
            self.trays = env.q.new_tensor([entry.trays for entry in bank])
            self.mounts = env.q.new_tensor([entry.mount for entry in bank])
            self.mocap = wp.to_torch(env.d.mocap_pos)
            self.tray_ids = [int(env.model.body(name).mocapid[0]) for name in TRAYS]
        else:
            self.active = torch.ones((env.n, len(self.names)), dtype=torch.bool, device=env.q.device)
            self.separation = c.separation
            radii = self.sizes[0, :, :2].norm(dim=1).sum()
            if self.separation <= radii.item()+2*c.xy_jitter[0]:
                raise ValueError("Object slots can overlap")

    def place(self, task, order, goal):
        self.order = order
        if self.expanded:
            # Both rows of a near/far pair have the same inventory. Filter
            # by requested object(s) so verbs and sides share possible starts.
            eligible = self.available[::2].T[task.objects[goal]]
            if task.has_stack:
                needs_base = task.stack_goals[goal] | task.stack_drop_goals[goal]
                base_ok = self.available[::2].T[task.stack_bases[goal]]
                eligible = torch.where(needs_base[:, None], eligible & base_ok, eligible)
            scores = torch.rand(eligible.shape, device=order.device)
            self.layout = 2*scores.masked_fill(~eligible, -1).argmax(1)+order
            self.active = self.available[self.layout]
            poses = self.layouts[self.layout]
            xyz = poses[:, :, :3].masked_fill(~self.active[:, :, None], 0.)
            self.midpoint = xyz.sum(1)/self.active.sum(1, keepdim=True)
            for body, pose in zip(self.poses, poses.unbind(1), strict=True):
                body.copy_(pose)
            self.mocap[:, self.tray_ids] = self.trays[self.layout]
            task.controls.mount.copy_(self.mounts[self.layout])
            task.centers = self.trays[self.layout, :, :2]
        else:
            for i, body in enumerate(self.poses):
                task.place_object(body, self.sizes[:, i])
                body[:, 0] += ((order ^ i).float()-.5)*self.separation
            self.midpoint = torch.stack(self.poses).mean(0)[:, :3]

    def select(self, env, index):
        self.index = index
        wp.to_torch(env.targets).copy_(self.geom_ids[index])
        env.half = self.sizes[self.rows, index]
        env.base_z = env.half[:, 2]
        self.refresh(env)

    def refresh(self, env):
        poses = torch.stack(self.poses, 1)
        self.all_poses = poses
        self.all_velocities = torch.stack(self.velocities, 1)
        env.sponge = poses[self.rows, self.index]
        env.xyz = env.sponge[:, :3]
        self.velocity = self.all_velocities[self.rows, self.index]
        self.raised = poses[:, :, 2] >= self.wrong_height
        self.other_raised = self.raised.scatter(1, self.index[:, None], False)
