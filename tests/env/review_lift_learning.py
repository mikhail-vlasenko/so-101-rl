"""Inspect saved wrist checkpoints without touching the final test set.

Run with WRIST_RUN pointing to an existing training run. Selection uses
the training run's validation seed. Report the chosen model on a fresh
seed with src.eval.
"""
import json
import os
from pathlib import Path

import numpy as np
import mujoco
import pytest
import torch

from src.evaluation.metrics import by_start, report
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.sim.env import setup, LiftEnv


def test_checkpoint_progress():
    out = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(out)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    env.reset()
    net = policy(env).eval()
    steps = [out/"initial.pt", *sorted(out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))]
    if (out/"final.pt").exists():
        steps.append(out/"final.pt")
    summary = {}
    for path in steps:
        net.load_state_dict(torch.load(path, weights_only=True))
        live = rollout(env, net, "live", False)
        assert np.isfinite(live["obs"]).all()
        row = report(live, slice(None))
        xyz, ee = live["obs"][:, :, :3], live["obs"][:, :, 3:6]
        grip = live["obs"][:, :, 6].astype(bool)
        row["approach"] = float((np.linalg.norm(xyz-ee, axis=-1).min(0) < .03).mean())
        row["raised"] = float((grip & (xyz[:, :, 2] > .06)).any(0).mean())
        for name, group in by_start(live, env.cube_index).items():
            row[name] = group["success"]
        summary[path.name] = row
        print(path.name, " ".join(f"{key}={value:.3f}" for key, value in row.items()), flush=True)
    (out/"validation.json").write_text(json.dumps(summary, indent=2)+"\n")


@pytest.mark.skipif("WRIST_CHECKPOINT" not in os.environ, reason="Set WRIST_CHECKPOINT to inspect actions")
def test_approach():
    path = Path(os.environ["WRIST_CHECKPOINT"])
    cfg = saved_config(path.parent)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    data = rollout(env, net, "live", False, save=True)
    assert np.isfinite(data["obs"]).all()
    print("action std", net.logstd.exp().detach().cpu().numpy())
    obs = data["obs"]
    won = data["success"]
    gap = np.linalg.norm(obs[:, :, :3]-obs[:, :, 3:6], axis=-1)
    jaw = data["q"][:, :, int(env.joints[-1])]
    # Compare jaw alignment at the first near approach before the object moves.
    near = gap < 0.025
    valid = near.any(0)
    trial = np.where(valid)[0]
    tick = near.argmax(0)[valid]
    pose = mujoco.MjData(env.model)
    centers, extents, normals = [], [], []
    for q, half in zip(data["q"][tick, trial], data["half"][valid], strict=True):
        pose.qpos[:] = q
        mujoco.mj_kinematics(env.model, pose)
        local = pose.xmat[env.gripper_id].reshape(3, 3).T
        axes = local @ pose.xmat[env.model.geom_bodyid[env.obj]].reshape(3, 3)
        centers.append(local @ (q[env.cube_index:env.cube_index+3]-pose.site_xpos[env.ee_id]))
        extents.append(np.abs(axes) @ half)
        normals.append(np.abs(axes[0]).max())
    center, extent = np.array(centers)*1000, np.array(extents)*1000
    for label, x in [("jaw", jaw[tick, trial]), ("angle_deg", np.degrees(np.arccos(normals))),
                     ("lateral_mm", center[:, 1]), ("depth_mm", center[:, 2]),
                     ("width_mm", extent[:, 0]*2), ("clearance_mm", center[:, 0]+20-extent[:, 0])]:
        groups = np.array_split(x.argsort(), 8)
        print(label, "means", np.round([x[g].mean() for g in groups], 2),
              "success", np.round([won[trial[g]].mean() for g in groups], 3))
    for label, mask in [("won", won), ("missed", ~data["pinch"]),
                        ("lost", data["pinch"] & ~won)]:
        print(label, mask.sum())
        for i in range(3, len(obs), 4):
            print(i+1, "gap_mm", np.round(np.percentile(gap[i, mask]*1000, [10, 50, 90])),
                  "jaw", np.round(np.percentile(jaw[i, mask], [10, 50, 90]), 2),
                  "pinched", round(obs[i, mask, 6].mean(), 2),
                  "ee_mm", round(obs[i, mask, 5].mean()*1000))


@pytest.mark.skipif("WRIST_EVAL" not in os.environ, reason="Set WRIST_EVAL for recorded trials")
def test_workspace_coverage():
    """Compare center placements and sponge sizes using stored evaluation trials."""
    out = Path(os.environ["WRIST_EVAL"])
    with np.load(out/"live.npz") as f:
        xyz = f["obs"][0, :, :3]
        won = f["success"]
        pinch = f["obs"][:, :, 6].any(0)
    with np.load(out/"replay.npz") as f:
        sides = f["half"]*2
        np.testing.assert_array_equal(won, f["success"])
    for label, x in zip(("x", "y", "long", "medium", "short"),
                        [xyz[:, 0], xyz[:, 1], *sides.T], strict=True):
        groups = np.array_split(x.argsort(), 5)
        print(label, "quintile means in mm", np.round([x[g].mean()*1000 for g in groups]),
              "grasp", np.round([pinch[g].mean() for g in groups], 3),
              "success", np.round([won[g].mean() for g in groups], 3))
