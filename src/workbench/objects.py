"""Goal-independent placement and target binding for two or four free bodies."""
import torch
import warp as wp

from src.policy.instruction import SUBJECTS, TABLETOP
from src.sim.contacts import LOOSE_OBJECT
from src.workbench.world import TRAYS


class Objects:
    def __init__(self, env, jaw, sponge_velocity):
        c = env.w.sort
        self.expanded = c.study == "tabletop"
        self.names = TABLETOP if self.expanded else SUBJECTS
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
        self.geom = self.ids[1]
        jaw[self.ids] = LOOSE_OBJECT
        self.rows = torch.arange(env.n, device=env.q.device)
        self.geom_ids = self.rows.new_tensor(self.ids)
        self.sizes = wp.to_torch(env.m.geom_size)[:, self.geom_ids]
        self.wrong_height = c.wrong_height
        if not self.sizes[0, :, 2].max() < self.wrong_height < env.height:
            raise ValueError("Wrong-object height must distinguish rest from a pickup")
        if self.expanded:
            from src.workbench.reachability import verified_layouts
            if env.w.curriculum.enabled or any(c.xy_jitter) or c.yaw_jitter:
                raise ValueError("Use the verified four-object bank without jitter or isolation")
            bank = verified_layouts(env, self.names)
            self.layouts = env.q.new_tensor([entry.poses for entry in bank])
            self.trays = env.q.new_tensor([entry.trays for entry in bank])
            self.mounts = env.q.new_tensor([entry.mount for entry in bank])
            self.mocap = wp.to_torch(env.d.mocap_pos)
            self.tray_ids = [int(env.model.body(name).mocapid[0]) for name in TRAYS]
        else:
            self.separation = c.separation
            radii = self.sizes[0, :, :2].norm(dim=1).sum()
            if self.separation <= radii.item()+2*c.xy_jitter[0]:
                raise ValueError("Object slots can overlap")

    def place(self, task, order):
        self.order = order
        if self.expanded:
            # Adjacent rows alternate near and far sponge starts.
            self.layout = 2*torch.randint(len(self.layouts)//2, order.shape, device=order.device)+order
            for body, pose in zip(self.poses, self.layouts[self.layout].unbind(1), strict=True):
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
        env.sponge = poses[self.rows, self.index]
        env.xyz = env.sponge[:, :3]
        self.velocity = torch.stack(self.velocities, 1)[self.rows, self.index]
        self.raised = poses[:, :, 2] >= self.wrong_height
        self.other_raised = self.raised.scatter(1, self.index[:, None], False)
