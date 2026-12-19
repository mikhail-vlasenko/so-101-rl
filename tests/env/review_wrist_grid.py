"""Can the wrist image predict fingertip height on a finer checkerboard?

Replay the same poses under each texture. Only the original image drives
the arm. Fit small regressors on approaches from one pose bank and test
on the other. The target is the lower of two tip spheres, not the minimum
distance to every collision mesh.
"""
import copy
import json
import os
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
import warp as wp

from research.eval_wrist import report, rollout, saved_config
from research.train_wrist import policy, setup, train
from research.wrist import ANGLE_SCALE, Wrist, config


def test_grid_pitch():
    cfg = config(["wrist.worlds=16", "wrist.checker.enabled=true"])
    side = OmegaConf.load("real/vision/camera_intrinsics.yaml").square_size_m
    assert cfg.wrist.checker.square_m == side
    env = Wrist(cfg)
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


def test_paired_renderer():
    cfg = config(["wrist.worlds=32", "wrist.start=workspace", "wrist.dr.scale=1",
                  "wrist.latency.enabled=true", "wrist.latency.drop_probability=0.5"])
    env, other = Wrist(cfg), Wrist(cfg)
    env.reset()
    for _ in range(5):
        torch.testing.assert_close(other.paired_frame(env), env.rgb, rtol=0, atol=0)
        env.step(torch.randn_like(env.actions))


def test_transfer_only_updates_vision(tmp_path):
    cfg = config(["wrist.worlds=32", "wrist.horizon=8", "wrist.updates=1", "wrist.ppo.epochs=1",
                  "wrist.ppo.batch=128", "wrist.alignment=true", "wrist.latency.enabled=true",
                  "wrist.dr.scale=1", "wrist.checker.transfer_batches=1",
                  "wrist.mount.enabled=false", "wrist.checker.enabled=false"])
    net = policy(Wrist(cfg))
    cfg.wrist.init_checkpoint = str(tmp_path/"coarse.pt")
    torch.save(net.state_dict(), cfg.wrist.init_checkpoint)
    cfg.wrist.mount.enabled = True
    cfg.wrist.checker.enabled = True
    train(tmp_path/"board", cfg)
    adapted = torch.load(tmp_path/"board"/"initial.pt", weights_only=True)
    changed = {k for k, v in net.state_dict().items() if not torch.equal(v, adapted[k])}
    assert {"image.0.weight", "correction.encoder.0.weight"} <= changed
    assert all(k.startswith(("image.", "correction.encoder.")) for k in changed)


@torch.no_grad()
def approaches(out, evaluation, batches):
    cfg = saved_config(out)
    w = cfg.wrist
    setup(w.eval_seed if evaluation else w.seed)
    env = Wrist(cfg, evaluation=evaluation)
    net = policy(env).eval()
    net.load_state_dict(torch.load(out/"final.pt", weights_only=True))
    assert env.latency and env.noise_model
    assert "checker" not in w or not w.checker.enabled
    grid = copy.deepcopy(cfg)
    OmegaConf.update(grid, "wrist.checker", config(["wrist.checker.enabled=true"]).wrist.checker,
                     force_add=True)
    board = Wrist(grid)
    repeat = wp.to_torch(env.m.mat_texrepeat)[:, env.model.material("groundplane").id]
    original = repeat.clone()
    square = OmegaConf.load("real/vision/camera_intrinsics.yaml").square_size_m
    # Warp's infinite plane UVs are half the distance in meters.
    # MuJoCo's checker has two squares across a texture period.
    pitches = [1/float(original[0, 0]), square, square*2]
    print("coarse and blue checker sides (m)", pitches, "matte checker (m)", grid.wrist.checker.square_m)
    ids = [env.model.geom(name+"_jaw_sph_tip1").id for name in ("fixed", "moving")]
    radii = torch.tensor(env.model.geom_size[ids, 0], device="cuda", dtype=torch.float32)
    fk = mjw.make_data(env.model, nworld=env.n, nconmax=0, njmax=0)

    def clearance(data):
        return (wp.to_torch(data.geom_xpos)[:, ids, 2]-radii).amin(1)*1000

    rows = []
    for _ in range(batches):
        env.reset()
        approaching = torch.ones(env.n, device="cuda", dtype=torch.bool)
        for i in range(w.horizon):
            state, _ = env.observe()
            wp.to_torch(fk.qpos)[:, env.joints] = state[:, :6]/ANGLE_SCALE+env.origin
            mjw.fwd_kinematics(env.m, fk)
            height = clearance(env.d)
            keep = approaching & (height >= 0) & (height <= 60)
            views = [env.rgb]
            for pitch in pitches[1:]:
                repeat.fill_(1/pitch)
                env._render_pose(env.latency.camera if i else env.d)
                frame = env.noise_model.image(env.rendered)
                if i:
                    frame = torch.where(env.latency.dropped[:, None, None, None], old[len(views)], frame)
                views.append(frame)
            repeat.copy_(original)
            views.append(board.paired_frame(env))
            old = views
            rows.append((height[keep], clearance(fk)[keep], state[keep],
                         (torch.stack(views, 1)[keep]*255).round().byte()))
            env.step(net.mean(env.rgb, state))
            approaching &= ~env.table_contact & ~env.grasp
        env.check()
    return tuple(torch.cat(values) for values in zip(*rows, strict=True))


class HeightProbe(nn.Module):
    def __init__(self, use_rgb, use_motors):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(512, 64), nn.SiLU()) if use_rgb else None
        self.motors = use_motors
        self.head = nn.Sequential(nn.Linear(64*use_rgb + 24*use_motors, 128), nn.SiLU(),
                                  nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, rgb, state):
        parts = [state] if self.motors else []
        if self.encoder is not None:
            parts.append(self.encoder(rgb.permute(0, 3, 1, 2).float()/127.5-1))
        return self.head(torch.cat(parts, 1)).squeeze(1)


@pytest.mark.skipif("WRIST_RUN" not in os.environ, reason="Needs the original coarse-table policy")
def test_grid_clearance():
    out = Path(os.environ["WRIST_RUN"])
    train, test = approaches(out, False, 8), approaches(out, True, 1)
    y, _, motors, frames = train
    target, fk, state, images = test
    assert len(y) > 10000 and len(target) > 1000
    assert not torch.equal(images[:, 0], images[:, 1])
    print("approach samples", len(y), len(target))

    def score(name, prediction):
        diff = (prediction-target).abs()
        assert diff.isfinite().all()
        print(name, "MAE mm", round(diff.mean().item(), 2), "within 15 mm",
              round(diff[target < 15].mean().item(), 2), flush=True)

    score("encoder FK", fk)
    for use_rgb, use_motors in [(False, True), (True, False), (True, True)]:
        for j in range(frames.shape[1] if use_rgb else 1):
            setup(523)
            net = HeightProbe(use_rgb, use_motors).cuda().to(memory_format=torch.channels_last)
            opt = torch.optim.Adam(net.parameters(), lr=.002, fused=True)
            for epoch in range(12):
                if epoch == 9:
                    opt.param_groups[0]["lr"] = .0005
                for idx in torch.randperm(len(y), device="cuda").split(512):
                    pred = net(frames[idx, j], motors[idx])
                    loss = (pred-(y[idx]-30)/30).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                score((use_rgb, use_motors, j), net(images[:, j], state)*30+30)


@pytest.mark.skipif("WRIST_GRID_RUN" not in os.environ, reason="Needs the three table training runs")
def test_grid_lifts():
    """Compare the original and board policies, including zero-shot transfer."""
    coarse = Path(os.environ["WRIST_RUN"])
    grid = Path(os.environ["WRIST_GRID_RUN"])
    seeds = [int(x) for x in os.environ["WRIST_TEST_SEEDS"].split(",")]
    adapted = Path(os.environ["WRIST_ADAPTED_RUN"])
    original, board, transfer = (saved_config(folder) for folder in (coarse, grid, adapted))
    w = board.wrist
    assert w.checker.enabled and w.latency.enabled and w.dr.scale > 0
    assert "checker" not in original.wrist or not original.wrist.checker.enabled
    settings = [k for k in w if k != "checker"]
    for cfg in (original, transfer):
        assert OmegaConf.masked_copy(cfg.wrist, settings) == OmegaConf.masked_copy(w, settings)
    assert transfer.wrist.checker.transfer_batches > 0
    assert "transfer_batches" not in w.checker or w.checker.transfer_batches == 0
    for k in ("enabled", "dark", "light", "square_m"):
        assert transfer.wrist.checker[k] == w.checker[k]
    assert len(set(seeds)) == len(seeds) and not {w.seed, w.eval_seed}.intersection(seeds)
    torch.testing.assert_close(torch.load(grid/"initial.pt", weights_only=True),
                               torch.load(coarse/"initial.pt", weights_only=True), atol=0, rtol=0)
    cases_by_scene = [(original, [("coarse", coarse)]),
                      (board, [("zero_shot", coarse), ("grid", grid), ("adapted", adapted)])]
    results = {name: [] for _, cases in cases_by_scene for name, _ in cases}
    for seed in seeds:
        for cfg, cases in cases_by_scene:
            cfg.wrist.eval_seed = seed
            setup(seed)
            env = Wrist(cfg, evaluation=True)
            net = policy(env).eval()
            for name, run in cases:
                net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
                data = rollout(env, net, "live", False, lift="recovery")
                if name == "coarse":
                    initial, half = data["initial"], data["half"]
                np.testing.assert_array_equal(initial, data["initial"])
                np.testing.assert_array_equal(half, data["half"])
                assert np.isfinite(data["table_peak_n"]).all()
                assert (data["floor_before_sponge"] <= data["floor"]).all()
                assert (data["floor_short"] <= data["floor"]).all()
                trials = {key: value for key, value in data.items() if value.ndim == 1}
                results[name].append(trials)
                print(seed, name, report(trials, slice(None)), flush=True)
            del net, env
    summary = {}
    paired = {}
    for name, groups in results.items():
        trials = {k: np.concatenate([group[k] for group in groups]) for k in groups[0]}
        np.savez(grid/f"grid_{name}.npz", **trials)
        row = report(trials, slice(None))
        row.update(n=len(trials["success"]), successes=int(trials["success"].sum()))
        summary[name] = row
        if name in {"coarse", "adapted"}:
            paired[name] = trials
    # Approximate paired 95% intervals conditional on the trained checkpoints.
    differences = {}
    for metric in ("success", "floor", "success_no_floor", "table_peak_n", "floor_before_sponge"):
        delta = paired["adapted"][metric].astype(float) - paired["coarse"][metric]
        margin = 1.96*delta.std(ddof=1)/np.sqrt(len(delta))
        differences[metric] = [delta.mean()-margin, delta.mean(), delta.mean()+margin]
    comparison = dict(seeds=seeds, scores=summary, adapted_minus_coarse_95=differences)
    (grid/"grid_comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False)+"\n")
