"""Opt-in timing of constraint capacity with fixed weights and matched starts.

Set WRIST_CAPACITY_POLICY to a staged-compatible 32px adaptive GRU state dict.
Report policy, rendering and physics time, excluding reset and optimization.
"""
import copy
import os
from pathlib import Path
from statistics import median

import pytest
import torch

from src.policy.model import policy
from src.policy.settings import config
from src.sim import env as lift_env
from src.sim.env import setup, LiftEnv
from src.training.curriculum import apply_level


@pytest.mark.skipif("WRIST_CAPACITY_POLICY" not in os.environ, reason="needs compatible weights")
@torch.no_grad()
def test_capacity(monkeypatch):
    cfg = config(["recipe=staged", "lift.worlds=1024"])
    w = cfg.lift
    setup(w.seed)
    weights = torch.load(Path(os.environ["WRIST_CAPACITY_POLICY"]), map_location="cpu", weights_only=True)
    def simulator(rows):
        with monkeypatch.context() as patch:
            patch.setattr(lift_env, "CONSTRAINT_ROWS", rows)
            env = LiftEnv(copy.deepcopy(cfg))
        apply_level(env, w, 0.)
        return env

    envs = {size: simulator(size) for size in (384, 512, 768)}
    net = policy(envs[384]).eval()
    net.load_state_dict(weights)
    times = {size: [] for size in envs}
    order = list(envs)
    for repeat in range(7):
        first = None
        for size in order:
            env = envs[size]
            torch.manual_seed(w.eval_seed+repeat)
            env.reset()
            if first is None:
                first = env.q.clone()
            else:
                torch.testing.assert_close(env.q, first)
            actor = net.episode()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(w.episode_ticks):
                state, _ = env.observe()
                env.step(actor.mean(env.rgb, state).masked_fill(env.success[:, None], 0))
            end.record()
            end.synchronize()
            env.check()
            ms = begin.elapsed_time(end)
            if repeat:
                times[size].append(ms)
            print("trial", repeat, size, round(ms, 2), "ms", env.success.sum().item(), "lifts", flush=True)
        order = order[1:]+order[:1]
    for size, trials in times.items():
        ratios = [t/b for t,b in zip(trials, times[384], strict=True)]
        print("rows", size, "median ms", median(trials), "paired overhead %", 100*(median(ratios)-1))
