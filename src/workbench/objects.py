"""Two independent free bodies with goal-independent placement and camera starts."""
import torch
import warp as wp

from src.sim.contacts import LOOSE_OBJECT


class Pair:
    def __init__(self, env, jaw, sponge_velocity):
        c = env.w.sort
        self.geom = env.model.geom("brick").id
        jaw[env.obj] = jaw[self.geom] = LOOSE_OBJECT
        self.sponge = env.sponge
        joint = env.model.joint("brick_joint")
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.brick = env.q[:, q:q+7]
        self.sponge_size = env.half
        self.brick_size = wp.to_torch(env.m.geom_size)[:, self.geom]
        self.v_sponge = sponge_velocity
        self.v_brick = env.v[:, v:v+6]
        self.separation = c.separation
        self.wrong_height = c.wrong_height
        radii = self.sponge_size[0, :2].norm() + self.brick_size[0, :2].norm()
        if self.separation <= radii.item()+2*c.xy_jitter[0]:
            raise ValueError("Object slots can overlap")
        if not max(self.sponge_size[0, 2], self.brick_size[0, 2]) < self.wrong_height < env.height:
            raise ValueError("Wrong-object height must distinguish rest from a pickup")

    def place(self, task, order):
        # The lower X slot is closer to the arm. Assign both orders equally
        # often for every training instruction, with independent jitter.
        self.order = order
        for i, (body, size) in enumerate(((self.sponge, self.sponge_size), (self.brick, self.brick_size))):
            task.place_object(body, size)
            body[:, 0] += ((order ^ i).float()-.5)*self.separation
        self.midpoint = (self.sponge[:, :3]+self.brick[:, :3])*.5

    def select(self, env, brick):
        self.target_brick = brick[:, None]
        wp.to_torch(env.targets).copy_(torch.where(brick, self.geom, env.obj))
        env.half = torch.where(self.target_brick, self.brick_size, self.sponge_size)
        env.base_z = env.half[:, 2]
        self.refresh(env)

    def refresh(self, env):
        # Both free joints remain in their original slots. The task interface
        # always reports the requested body, including in privileged labels.
        env.sponge = torch.where(self.target_brick, self.brick, self.sponge)
        env.xyz = env.sponge[:, :3]
        self.velocity = torch.where(self.target_brick, self.v_brick, self.v_sponge)
        self.other_z = torch.where(self.target_brick[:, 0], self.sponge[:, 2], self.brick[:, 2])
