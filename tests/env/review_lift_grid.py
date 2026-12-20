"""Check the rendered board against the physical square pitch."""
import mujoco_warp as mjw
from omegaconf import OmegaConf
import torch
import warp as wp

from src.policy.settings import config
from src.sim.env import LiftEnv


def test_grid_pitch():
    cfg = config(["lift.worlds=16", "lift.size=32", "lift.hiwonder.enabled=false",
                  "lift.dr.scale=0", "lift.workspace.min_pixels=4"])
    side = OmegaConf.load("real/vision/camera_intrinsics.yaml").square_size_m
    assert cfg.lift.checker.square_m == side
    env = LiftEnv(cfg)
    env.reset()
    # At z=8 squares with a 90 degree view, expect 16 squares across the image.
    cam = env.model.camera("wrist").id
    wp.to_torch(env.d.cam_xpos)[:, cam] = torch.tensor([1., 1., 8*side], device="cuda")
    wp.to_torch(env.d.cam_xmat)[:, cam] = torch.eye(3, device="cuda")
    mjw.refit_bvh(env.m, env.d, env.rc)
    mjw.render(env.m, env.d, env.rc)
    mjw.get_rgb(env.rc, 0, env.image)
    level = env.rendered[0].mean(2)
    white = level > (level.amin()+level.amax())/2
    assert (white[1:] != white[:-1]).sum(0).median() == 15
    assert (white[:, 1:] != white[:, :-1]).sum(1).median() == 15
