"""Matched unassisted wrist rollouts with independent action and environment RNGs."""
import copy
import hashlib
import json

import numpy as np
import torch

from src.evaluation.conditions import ActionNoise, Condition
from src.evaluation.metrics import hold_events, jaw_events
from src.evaluation.rollout import reset_trial
from src.metrics.wandb import log_evaluation
from src.policy.checkpoint import load_weights, saved_config
from src.policy.model import policy
from src.policy.settings import randomized
from src.sim.env import LiftEnv, setup
from src.tasks import drawer
from src.training.curriculum import apply_level
from real.twin.constants import DRIVE_SESSION


class ReplayLift(LiftEnv):
    def _advance(self):
        # Enable stable contact ordering and reductions before CUDA graph capture.
        self.m.opt.deterministic = True
        super()._advance()


def trial(env, net, sample, condition=None):
    w = env.w
    reset_trial(env)
    initial = env.q.clone()
    actor = net.episode()
    ticks = w.episode_ticks or w.horizon
    device = env.q.device
    if condition is not None:
        condition.start(env)
    noise = ActionNoise(env, net, ticks) if sample else None
    finite = torch.ones((), dtype=torch.bool, device=device)
    grips, heights, jaws, peaks = [], [], [], []
    track_done = condition is not None and net.done is not None
    for _ in range(ticks):
        state, _ = env.observe()
        done_truth = env.done_target if track_done else None
        mean, logstd = actor.distribution(env.rgb, state)
        std = logstd.exp()
        finite &= std.isfinite().all()
        action = noise.sample(mean, std) if noise else mean
        env.step(action)
        if condition is not None:
            condition.record(env, action,
                             done_prob=actor.done_prob if track_done else None,
                             done_truth=done_truth)
        _, grip, high = env.substeps()
        grips.append(grip)
        heights.append(high)
        jaws.append(env.q[:, env.joints[-1:]].squeeze(1))
        peaks.append(env.table_peak_n)
    env.check()
    first, _, _ = hold_events(torch.cat(heights), w.hold_ticks*env.steps)
    hold = (first+env.steps-1)//env.steps
    if condition is not None:
        condition.finish(env, hold, hold)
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
    if drawer.enabled(w) or not w.episode_ticks or not w.latency.enabled or not w.dr.scale:
        raise ValueError("Replay needs recurrent workspace lift with a deadline, latency and sensor DR")
    if w.eval_seed == w.seed:
        raise ValueError("Evaluation needs a separate seed")
    initial = load_weights(root/"initial.pt")
    result = dict(seed=w.seed, eval_seed=w.eval_seed, worlds=w.worlds, drive_session=DRIVE_SESSION,
                  initial_std=initial["logstd"].exp().tolist(),
                  initial_weights=fingerprint(initial[k] for k in sorted(initial) if k != "logstd"))
    result["shared_weights"] = fingerprint(initial[k] for k in sorted(initial)
                                           if k != "logstd" and not k.startswith("spread."))
    setup(w.eval_seed)
    env = ReplayLift(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(load_weights(root/"final.pt"))
    control = None
    if reference is not None:
        other = saved_config(reference.parent).lift
        if drawer.enabled(other) or (other.size, other.input_mode) != (w.size, w.input_mode):
            raise ValueError("The reference must use the same lift camera and input mode")
        control = policy(env, settings=other).eval()
        control.load_state_dict(load_weights(reference))
        result["reference_run"] = reference.parent.name
    result.update(paired_scores(env, net, control=control))
    out.mkdir()
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for mode in ("mean", "sample", "nominal"):
        print(mode, "lifts", result[mode]["ten"], "recoveries", result[mode]["recovered"], flush=True)
    log_evaluation(root)


@torch.no_grad()
def paired_scores(env, net, *, live=None, control=None):
    """Reuse the video rollout when available. Run nominal trials last, on fresh starts."""
    w = env.w
    conditions = {}
    result = dict(conditions=conditions, episode_ticks=w.episode_ticks or w.horizon, short_ticks=w.horizon)
    varied = env.randomization and randomized(w)
    for dr_on in ([True, False] if varied else [False]):
        if varied and not dr_on:
            apply_level(env, copy.deepcopy(w), 0.)
        prefix = "" if dr_on else "nominal_"
        mean = live
        if mean is None:
            mean = Condition()
            _, row = trial(env, net, False, mean)
            result["mean" if dr_on else "nominal"] = summarize(row)
        live = None
        sample = Condition()
        _, row = trial(env, net, True, sample)
        result[prefix+"sample"] = summarize(row)
        conditions["dr_on" if dr_on else "dr_off"] = mean.pair(sample)
        result[prefix+"starts"] = fingerprint(mean.initial)
        if control is not None:
            start, row = trial(env, control, False)
            if fingerprint([start, env.half]) != result[prefix+"starts"]:
                raise ValueError("Unpaired reference starts")
            result["reference_mean" if dr_on else "reference_nominal"] = summarize(row)
    return result
