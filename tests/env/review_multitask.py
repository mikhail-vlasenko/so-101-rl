"""Visual check of matched Workbench starts at the actual policy resolution.

Run with pytest -s tests/env/review_multitask.py. Write one local contact sheet
per scene, alternating near/far object order in the paired scenes.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

pytest.importorskip("mujoco_warp")
from src.evaluation.rollout import reset_trial
from src.policy.model import policy_rgb
from src.policy.settings import config
from src.sim.env import LiftEnv, setup


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Warp on CUDA")
@pytest.mark.parametrize("recipe", ["direction", "selection", "combined"])
def test_wrist_commands(recipe):
    cfg = config(["recipe="+recipe, "lift.worlds=48"])
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    reset_trial(env)
    task = env.sort
    rgb = policy_rgb(env.rgb, env.w.input_mode)
    ids = list(range(12))
    if task.pair:
        slots = task.pair.order
        first, second = [(slots == i).nonzero().flatten()[:6] for i in range(2)]
        ids = torch.stack((first, second), 1).flatten()
    for i in range(len(task.goals)):
        task.instruct(env, torch.full_like(task.goal, i))
        torch.testing.assert_close(policy_rgb(env.rgb, env.w.input_mode), rgb, rtol=0, atol=0)
    frames = rgb[ids].mul(255).round().clamp(0, 255).byte().cpu().numpy()
    sheet = np.vstack([np.hstack(row) for row in np.split(frames, 3)])
    image = Image.fromarray(sheet)
    dest = Path("outputs/instructions")
    dest.mkdir(parents=True, exist_ok=True)
    image.resize((image.width*5, image.height*5), Image.Resampling.NEAREST).save(dest/(recipe+".png"))
