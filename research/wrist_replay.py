"""Matched unassisted wrist rollouts with independent action and environment RNGs."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from research.eval_wrist import evaluate, saved_config
from research.train_wrist import Episode, policy, setup
from research.wrist import Wrist, hold_progress
from research.wrist_curriculum import apply_level


class ReplayWrist(Wrist):
    def _advance(self):
        # Enable stable contact ordering and reductions before CUDA graph capture.
        self.m.opt.deterministic = True
        super()._advance()


def trial(env, net, scale, rho, seed, delayed, *, record_spread=False):
    w = env.w
    torch.manual_seed(w.eval_seed)
    if env.dynamics:
        env.dynamics.seed(w.eval_seed)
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


def fingerprint(tensors):
    digest = hashlib.sha256()
    for x in tensors:
        digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def summarize(row):
    metrics = {}
    for key in ("short", "ten", "empty", "retry", "recovered", "solver_limit"):
        metrics[key] = int(row[key].sum())
    metrics["table"] = int((row["peak_n"] > 0).sum())
    metrics["lift_bits"] = np.packbits(row["ten"]).tobytes().hex()
    return metrics


@torch.no_grad()
def audit(root, reference=None):
    cfg = saved_config(root)
    w = cfg.wrist
    if not (w.gru and w.episode_ticks and w.latency.enabled and w.dr.scale):
        evaluate(root, [], checkpoint="final.pt", lift="policy")
        return
    if w.eval_seed == w.seed:
        raise ValueError("Evaluation needs a separate seed")
    initial = torch.load(root/"initial.pt", weights_only=True, map_location="cpu")
    result = dict(seed=w.seed, eval_seed=w.eval_seed, worlds=w.worlds,
                  initial_std=initial["logstd"].exp().tolist(),
                  initial_weights=fingerprint(initial[k] for k in sorted(initial) if k != "logstd"))
    result["shared_weights"] = fingerprint(initial[k] for k in sorted(initial)
                                           if k != "logstd" and not k.startswith("spread."))
    setup(w.eval_seed)
    env = ReplayWrist(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(torch.load(root/"final.pt", weights_only=True))
    if reference is not None:
        control = policy(env).eval()
        control.load_state_dict(torch.load(reference, weights_only=True))
        result["reference_run"] = reference.parent.name
    for mode, scale in (("mean", 0), ("sample", 1)):
        start, _, row = trial(env, net, scale, net.rho, w.eval_seed+w.seed, False, record_spread=True)
        signature = fingerprint([start, env.half])
        if mode == "mean":
            result["starts"] = signature
        elif signature != result["starts"]:
            raise ValueError("Unpaired initial conditions")
        if not np.isfinite(row["spread"]).all():
            raise ValueError("Nonfinite exploration scale")
        result[mode] = summarize(row)
        print(mode, "lifts", result[mode]["ten"], "recoveries", result[mode]["recovered"], flush=True)
        if reference is not None and mode == "mean":
            result["reference_mean"] = compare_control(env, control, signature)
    if w.curriculum.enabled or "parent_job" in w:
        # A run that never crosses the gate still needs a nominal acquisition score.
        # Suppressing sensor variation may change visibility rejection and the starts.
        apply_level(env, copy.deepcopy(w), 0.)
        start, _, row = trial(env, net, 0, net.rho, w.eval_seed+w.seed, False, record_spread=True)
        result["nominal_starts"] = fingerprint([start, env.half])
        result["nominal"] = summarize(row)
        print("nominal lifts", result["nominal"]["ten"], flush=True)
        if reference is not None:
            result["reference_nominal"] = compare_control(env, control, result["nominal_starts"])
    out = root/"eval_unassisted"
    out.mkdir()
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def compare_control(env, net, expected):
    """Run the previous policy on the same fitted plant and paired starts."""
    w = env.w
    start, _, row = trial(env, net, 0, net.rho, w.eval_seed+w.seed, False, record_spread=True)
    if fingerprint([start, env.half]) != expected:
        raise ValueError("Reference policy saw different initial states")
    return summarize(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    audit(args.run, args.reference)
