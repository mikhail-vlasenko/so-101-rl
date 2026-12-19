"""Frozen GRU noise sweep. Run with WRIST_EXPLORE pointing to the gru-ten directory.

Replay the deterministic prefix to each world's first unloaded closure. The
first perturbed action is the following tick. Use independent action RNGs so
the camera, motor errors and delays are paired across rollout conditions.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from research.eval_wrist import saved_config
from research.train_wrist import Episode, policy, setup
from research.wrist import Wrist, hold_progress
from research.wrist_credit import run_dir
from research.wrist_spread import conditions


class ReplayWrist(Wrist):
    def _advance(self):
        # Enable stable contact ordering and reductions before CUDA graph capture.
        self.m.opt.deterministic = True
        super()._advance()


def trial(env, net, scale, rho, seed, delayed, *, record_spread=False):
    w = env.w
    torch.manual_seed(w.eval_seed)
    env.noise_model.generator.manual_seed(w.eval_seed)
    env.latency.seed(w.eval_seed)
    env.reset()
    initial = env.q.clone()
    actor = Episode(net)
    ticks = w.episode_ticks
    gen = torch.Generator(device="cuda").manual_seed(seed)
    draws = torch.randn(ticks, *env.actions.shape, device="cuda", generator=gen)
    spreads = []
    streak = torch.zeros_like(env.streak)
    empty = torch.full_like(streak, ticks+1)
    retry = empty.clone()
    hold = empty.clone()
    peak = torch.zeros_like(env.table_peak_n)
    z = torch.zeros_like(env.actions)
    branch = None
    for t in range(1, ticks+1):
        state, _ = env.observe()
        mean, logstd = actor.distribution(env.rgb, state)
        std = logstd.exp()
        if record_spread:
            spreads.append(std)
        innovation = draws[t-1]
        ar = rho*z + math.sqrt(1-rho*rho)*innovation
        if delayed:
            start = empty+1
            z = torch.where((start == t)[:, None], innovation, ar)
            z.masked_fill_((start > t)[:, None], 0.)
        else:
            z = innovation if t == 1 else ar
        env.step(mean+scale*std*z)
        _, grip, high = env.substeps()
        streak, won = hold_progress(streak, high, w.hold_ticks*env.steps)
        peak = torch.where(hold > t, torch.maximum(peak, env.table_peak_n), peak)
        hold.masked_fill_(won & (hold > t), t)
        jaw = env.q[:, env.joints[-1:]].squeeze(1)
        missed = (jaw < w.recovery.empty_rad) & ~grip.any(0) & (hold > t) & (empty > t)
        empty.masked_fill_(missed, t)
        retry.masked_fill_((empty < t) & (jaw > .1) & (hold > t) & (retry > t), t)
        if delayed or (scale == 0 and not record_spread):
            snapshot = torch.cat((env.q, env.v, env.target, actor.hidden[0]), 1)
            if branch is None:
                branch = torch.zeros_like(snapshot)
            branch = torch.where(missed[:, None], snapshot, branch)
    env.check()
    short = hold <= w.horizon
    ten = hold <= ticks
    reopened = retry <= ticks
    row = dict(short=short, ten=ten, empty=empty <= ticks, retry=reopened,
               recovered=reopened & ten, empty_tick=empty, hold_tick=hold, peak_n=peak,
               solver_limit=env.overflow != 0)
    if record_spread:
        row["spread"] = torch.stack(spreads)
    return initial, branch, {k: v.cpu().numpy() for k, v in row.items()}


@pytest.mark.skipif("WRIST_EXPLORE" not in os.environ, reason="requires original wrist GRU")
@torch.no_grad()
def test_exploration():
    run = Path(os.environ["WRIST_EXPLORE"])
    cfg = saved_config(run)
    w = cfg.wrist
    assert w.gru and not w.reopen_batches and w.input_mode == "area2"
    w.eval_seed = 302257
    with np.load(run/f"retry_{w.eval_seed}"/"initial-policy.npz") as audit:
        w.worlds = len(audit["initial"])
        setup(w.eval_seed)
        env = ReplayWrist(cfg, evaluation=True)
        assert w.episode_ticks*env.steps*env.model.opt.timestep == pytest.approx(10.)
        net = policy(env).eval()
        net.load_state_dict(torch.load(run/"initial.pt", weights_only=True))
        print("std", net.logstd.exp().tolist(), flush=True)
        out = run/f"noise_{w.eval_seed}"
        out.mkdir(exist_ok=True)
        initial, branch, base = trial(env, net, 0, 0, 0, False)
        np.testing.assert_array_equal(initial.cpu().numpy(), audit["initial"])
        np.testing.assert_array_equal(env.half.cpu().numpy(), audit["half"])
        for key in ("short", "ten", "empty", "retry", "recovered"):
            print(key, base[key].sum(), "differences", (base[key] != audit[key]).sum(), flush=True)
    np.savez(out/"baseline.npz", **base)
    missed = base["empty"] & ~base["ten"]
    for i in range(10):
        seed = 716371+i
        for delayed in (True, False):
            if not delayed and i >= 4:
                continue
            for rho in (0., .9):
                for scale in (1, 3, 6):
                    tag = f"{'miss' if delayed else 'full'}-{scale}-{rho}-{seed}"
                    start, fork, row = trial(env, net, scale, rho, seed, delayed)
                    assert torch.equal(initial, start)
                    if delayed:
                        matched = (branch == fork).all(1).cpu().numpy()
                        print("unmatched", (~matched).sum(), flush=True)
                        assert matched.all()
                        np.testing.assert_array_equal(row["empty_tick"], base["empty_tick"])
                    np.savez(out/(tag+".npz"), **row)
                    print(tag, "lifts", row["ten"].sum(), "new after miss",
                          row["ten"][missed].sum(), flush=True)


@pytest.mark.skipif("WRIST_SPREAD" not in os.environ, reason="requires paired PPO continuations")
@torch.no_grad()
def test_spread_audit():
    """Unassisted rollouts only. All miss labels are for offline analysis."""
    root = Path(os.environ["WRIST_SPREAD"])
    seeds = [int(s) for s in os.environ["WRIST_SEEDS"].split(",")]
    eval_seed = int(os.environ["WRIST_EVAL_SEED"])
    assert eval_seed not in seeds
    multipliers = [int(s) for s in os.environ.get("WRIST_INITIAL_SPREADS", "").split()]
    ref_name = f"global-ar-{multipliers[0]}x" if multipliers else "global-ar"
    cfg = saved_config(root/str(seeds[0])/ref_name)
    w = cfg.wrist
    assert w.gru and not w.reopen_batches and not w.checker.transfer_batches
    rho = w.ppo.noise_rho
    w.eval_seed = eval_seed
    w.worlds = 1024
    setup(eval_seed)
    env = ReplayWrist(cfg, evaluation=True)
    out = root/f"audit_{eval_seed}"
    out.mkdir(exist_ok=True)
    net = policy(env).eval()
    parent = torch.load(w.init_checkpoint, weights_only=True)
    net.load_state_dict(parent)
    ref, _, base = trial(env, net, 0, 0, 0, False, record_spread=True)
    half = env.half.clone()
    np.savez(out/"parent.npz", **base)
    print("parent", base["ten"].sum(), base["recovered"].sum(), flush=True)
    for seed in seeds:
        for name, (adaptive, corr, multiplier) in conditions(rho, multipliers).items():
            run = root/str(seed)/name
            saved = saved_config(run).wrist
            w.seed = seed
            w.ppo.adaptive_spread = adaptive
            w.ppo.noise_rho = corr
            w.ppo.init_spread_multiplier = multiplier
            saved.worlds, saved.eval_seed = w.worlds, eval_seed
            assert saved == w
            before = torch.load(run/"initial.pt", weights_only=True)
            assert all(torch.equal(value, before[key]) for key, value in parent.items() if key != "logstd")
            torch.testing.assert_close(before["logstd"].exp(), parent["logstd"].exp()*multiplier)
            if adaptive:
                assert before["spread.2.weight"].count_nonzero() == before["spread.2.bias"].count_nonzero() == 0
                assert before["logstd"].exp().min() >= w.ppo.spread_min
                assert before["logstd"].exp().max() <= w.ppo.spread_max
            net = policy(env).eval()
            net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
            if adaptive:
                assert net.spread[-1].weight.abs().max() > 0
            for mode, scale in (("mean", 0), ("sample", 1)):
                initial, _, row = trial(env, net, scale, corr, eval_seed+seed, False, record_spread=True)
                assert torch.equal(initial, ref) and torch.equal(env.half, half)
                assert np.isfinite(row["spread"]).all()
                tag = f"{seed}-{name}-{mode}"
                np.savez(out/(tag+".npz"), **row)
                print(tag, "lifts", row["ten"].sum(), "recovered", row["recovered"].sum(), flush=True)


@pytest.mark.skipif("WRIST_REFERENCE" not in os.environ, reason="requires a completed spread audit")
@torch.no_grad()
def test_spread_reference():
    """Compare a separate GRU checkpoint under the exact same mean-action audit."""
    reference = Path(os.environ["WRIST_REFERENCE"])
    cfg = saved_config(reference.parent)
    w = cfg.wrist
    w.eval_seed = int(os.environ["WRIST_EVAL_SEED"])
    out = Path(os.environ["WRIST_SPREAD"])/f"audit_{w.eval_seed}"
    with np.load(out/"parent.npz") as parent:
        w.worlds = len(parent["ten"])
        setup(w.eval_seed)
        env = ReplayWrist(cfg, evaluation=True)
        net = policy(env).eval()
        net.load_state_dict(torch.load(w.init_checkpoint, weights_only=True))
        ref, _, check = trial(env, net, 0, 0, 0, False, record_spread=True)
        for key in ("short", "ten", "empty_tick", "hold_tick", "retry", "recovered"):
            np.testing.assert_array_equal(check[key], parent[key])
    net.load_state_dict(torch.load(reference, weights_only=True))
    start, _, row = trial(env, net, 0, 0, 0, False, record_spread=True)
    assert torch.equal(start, ref)
    np.savez(out/f"{reference.parent.name}-{reference.stem}.npz", **row)
    print(reference, "lifts", row["ten"].sum(), "recovered", row["recovered"].sum())


@pytest.mark.skipif("WRIST_CREDIT" not in os.environ, reason="requires paired credit assignment runs")
@torch.no_grad()
def test_credit_audit():
    """Compare final policies on paired mean-action and sampled rollouts."""
    root = Path(os.environ["WRIST_CREDIT"])
    grid = json.loads((root/"grid.json").read_text())
    baseline = Path(grid["baseline"])
    eval_seed = int(os.environ["WRIST_EVAL_SEED"])
    assert eval_seed not in grid["seeds"]
    cfg = saved_config(run_dir(root, baseline, grid["seeds"][0], "baseline"))
    w = cfg.wrist
    for seed in grid["seeds"]:
        before = None
        w.seed = seed
        for name, (gamma, lam) in grid["settings"].items():
            path = run_dir(root, baseline, seed, name)
            w.ppo.gamma, w.ppo.gae_lambda = gamma, lam
            assert w == saved_config(path).wrist
            initial = torch.load(path/"initial.pt", weights_only=True, map_location="cpu")
            if before is None:
                before = initial
            torch.testing.assert_close(initial, before, atol=0, rtol=0)

    w.eval_seed = eval_seed
    w.worlds = 1024
    setup(eval_seed)
    env = ReplayWrist(cfg, evaluation=True)
    net = policy(env).eval()
    out = root/f"audit_{eval_seed}"
    out.mkdir(exist_ok=True)
    ref = None
    previous = baseline/out.name
    for seed in grid["seeds"]:
        for name in grid["settings"]:
            run = run_dir(root, baseline, seed, name)
            net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
            for mode, scale in (("mean", 0), ("sample", 1)):
                start, _, row = trial(env, net, scale, net.rho, eval_seed+seed, False, record_spread=True)
                if ref is None:
                    ref, half = start, env.half.clone()
                assert torch.equal(ref, start) and torch.equal(half, env.half)
                assert np.isfinite(row["spread"]).all()
                if name == "baseline" and previous.exists():
                    with np.load(previous/f"{seed}-{run.name}-{mode}.npz") as prior:
                        for key in ("ten", "short", "empty_tick", "hold_tick", "recovered"):
                            np.testing.assert_array_equal(row[key], prior[key])
                tag = f"{seed}-{name}-{mode}"
                np.savez(out/(tag+".npz"), **row)
                print(tag, "lifts", row["ten"].sum(), "recovered", row["recovered"].sum(), flush=True)
