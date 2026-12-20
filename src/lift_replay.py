"""Matched unassisted wrist rollouts with independent action and environment RNGs."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.tasks import drawer
from src.training.curriculum import apply_level
from src.eval import hold_events, jaw_events, reset_trial, saved_config
from src.sim.env import LiftEnv
from src.train import policy, setup
from real.twin.constants import DRIVE_SESSION


class ReplayLift(LiftEnv):
    def _advance(self):
        # Enable stable contact ordering and reductions before CUDA graph capture.
        self.m.opt.deterministic = True
        super()._advance()


def trial(env, net, sample):
    w = env.w
    reset_trial(env)
    initial = env.q.clone()
    actor = net.episode()
    ticks = w.episode_ticks
    device = env.q.device
    if sample:
        gen = torch.Generator(device=device).manual_seed(w.eval_seed+w.seed)
        draws = torch.randn(ticks, *env.actions.shape, device=device, generator=gen)
        rho = net.rho
    finite = torch.ones((), dtype=torch.bool, device=device)
    grips, heights, jaws, peaks = [], [], [], []
    for t in range(ticks):
        state, _ = env.observe()
        mean, logstd = actor.distribution(env.rgb, state)
        std = logstd.exp()
        finite &= std.isfinite().all()
        if sample:
            z = draws[t] if t == 0 else rho*z + math.sqrt(1-rho*rho)*draws[t]
            mean = mean + std*z
        env.step(mean)
        _, grip, high = env.substeps()
        grips.append(grip)
        heights.append(high)
        jaws.append(env.q[:, env.joints[-1:]].squeeze(1))
        peaks.append(env.table_peak_n)
    env.check()
    first, _, _ = hold_events(torch.cat(heights), w.hold_ticks*env.steps)
    hold = (first+env.steps-1)//env.steps
    ten = hold <= ticks
    empty, retry = jaw_events(torch.stack(jaws), torch.cat(grips), w.recovery.empty_rad)
    # A recovery needs an earlier miss and retry. Force includes the winning
    # tick, even if the lift completed partway through it.
    times = torch.arange(1, ticks+1, device=device)[:, None]
    peak = torch.where(times <= hold, torch.stack(peaks), 0.).amax(0)
    row = dict(short=ten & (hold <= w.horizon), ten=ten, empty=empty < hold,
               retry=retry < hold, recovered=(retry < hold) & ten, peak_n=peak,
               solver_limit=env.overflow != 0)
    if not finite:
        raise ValueError("Nonfinite exploration scale")
    return initial, {k: v.cpu().numpy() for k, v in row.items()}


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
    out = root/"eval_unassisted"
    if out.exists():
        raise FileExistsError(f"Audit already exists at {out}")
    cfg = saved_config(root)
    w = cfg.lift
    if (drawer.enabled(w) or w.memory == "feedforward"
            or not w.episode_ticks or not w.latency.enabled or not w.dr.scale):
        raise ValueError("Replay needs recurrent workspace lift with a deadline, latency and sensor DR")
    if w.eval_seed == w.seed:
        raise ValueError("Evaluation needs a separate seed")
    initial = torch.load(root/"initial.pt", weights_only=True, map_location="cpu")
    result = dict(seed=w.seed, eval_seed=w.eval_seed, worlds=w.worlds, drive_session=DRIVE_SESSION,
                  initial_std=initial["logstd"].exp().tolist(),
                  initial_weights=fingerprint(initial[k] for k in sorted(initial) if k != "logstd"))
    result["shared_weights"] = fingerprint(initial[k] for k in sorted(initial)
                                           if k != "logstd" and not k.startswith("spread."))
    setup(w.eval_seed)
    env = ReplayLift(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(torch.load(root/"final.pt", weights_only=True))
    control = None
    if reference is not None:
        other = saved_config(reference.parent).lift
        if drawer.enabled(other) or (other.size, other.input_mode) != (w.size, w.input_mode):
            raise ValueError("The reference must use the same lift camera and input mode")
        control = policy(env, settings=other).eval()
        control.load_state_dict(torch.load(reference, weights_only=True))
        result["reference_run"] = reference.parent.name
    result["mean"], result["starts"] = measure(env, net)
    result["sample"], _ = measure(env, net, sample=True, expected=result["starts"])
    if control is not None:
        result["reference_mean"], _ = measure(env, control, expected=result["starts"])

    # Suppressing sensor variation may change visibility rejection and the starts.
    apply_level(env, copy.deepcopy(w), 0.)
    result["nominal"], result["nominal_starts"] = measure(env, net)
    if control is not None:
        result["reference_nominal"], _ = measure(env, control, expected=result["nominal_starts"])
    result["episode_ticks"] = w.episode_ticks
    out.mkdir()
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for mode in ("mean", "sample", "nominal"):
        print(mode, "lifts", result[mode]["ten"], "recoveries", result[mode]["recovered"], flush=True)


def measure(env, net, *, sample=False, expected=None):
    start, row = trial(env, net, sample)
    signature = fingerprint([start, env.half])
    if expected is not None and signature != expected:
        raise ValueError("Unpaired initial conditions")
    return summarize(row), signature


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Reference weights beside their config.yaml")
    args = parser.parse_args()
    audit(args.run, args.reference)
