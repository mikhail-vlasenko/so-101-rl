"""Held-out sponge machine trials. Only reset GRU history at input acceptance.

Run the frozen policy on the same starts and hidden cases twice. This
intervention leaves physical memory (including posture) intact. A high
cleared score does not establish that the policy is memoryless.
"""
import json

import numpy as np
import torch

from real.twin.constants import DRIVE_SESSION
from src.evaluation.rollout import reset_trial
from src.policy.checkpoint import load_weights
from src.tasks.sponge_machine import MEMORY_BITS


@torch.no_grad()
def trial(env, net, *, clear, save):
    task = env.machine
    reset_trial(env)
    initial, cases = env.q.clone(), task.case.clone()
    actor = net.episode()
    rows = torch.arange(min(16, env.n), device=env.q.device)
    frames, poses, colors = [], [], []
    probe = task.c.memory_weight and (task.c.single_tray or task.schedule.stage in ("transfer", "rule", "delay"))
    if probe:
        snapshot = torch.zeros_like(task.memory_labels())
        sampled = torch.zeros_like(task.second)
    for _ in range(env.limit):
        state, _ = env.observe()
        frame = net.prepare(env.rgb)
        if save:
            frames.append((frame[rows]*255).round().byte())
            poses.append(env.q[rows])
            colors.append(task.color[rows])
        if clear and actor.hidden is not None:
            actor.hidden.masked_fill_(task.just_accepted[None, :, None], 0.)
        action, _ = actor.distribution_prepared(frame, state)
        env.step(action.masked_fill(env.done[:, None], 0.))
        if probe:
            # Use the policy state that issued the first successful output pickup.
            snapshot = torch.where((task.second & ~sampled)[:, None],
                                   actor.hidden[-1, :, :snapshot.size(1)], snapshot)
            sampled |= task.second
    env.check()
    metrics = task.metrics()
    if probe and sampled.any():
        target = task.memory_labels()[sampled]
        accuracy = ((snapshot[sampled] > 0) == (target > 0)).float().mean(0)
        metrics["probe_trials"] = int(sampled.sum())
        for key, value in zip(MEMORY_BITS[:target.size(1)], accuracy.tolist(), strict=True):
            metrics["probe_"+key] = value
    metrics.update(success=env.success.float().mean().item(), successes=int(env.success.sum()),
                   solver_limit=(env.overflow != 0).float().mean().item())
    clip = {}
    if save:
        clip = dict(rows=rows, q=torch.stack(poses), rgb=torch.stack(frames),
                    color=torch.stack(colors), sign=1-2*task.source, success=env.success,
                    case=cases, placed=task.placed, correct=task.correct,
                    hold_time=task.finish_tick*task.tick_seconds,
                    half=env.half[rows], light_dir=env.lighting.direction[rows],
                    diffuse=env.lighting.diffuse[rows], table_rgb=env.lighting.table[rows])
        clip = {key: value.cpu().numpy() for key, value in clip.items()}
    return metrics, clip, initial, cases


def evaluate_machine(out, env, net, checkpoints, progress, stage):
    w, schedule = env.w, env.machine.schedule
    history = []
    for path in checkpoints:
        net.load_state_dict(load_weights(path))
        row = None
        if path.stem != "initial" and progress:
            row = progress[-1 if path.stem == "final" else int(path.stem[4:])-1]
        if stage is None and row is not None:
            schedule.stage = row["stage"]
            schedule.delay = list(w.machine.delay_ticks).index(row["delay_ticks"])
            schedule.ramp = round(w.machine.rule_updates*row["rule_strength"])
        last = path == checkpoints[-1]
        score, clip, initial, cases = trial(env, net, clear=False, save=last)
        score.update(seconds=row["seconds"] if row else 0., checkpoint=path.name)
        history.append(score)
        print(path.name, score, flush=True)
    if schedule.stage in ("transfer", "rule", "delay"):
        cleared, _, repeat, repeated_cases = trial(env, net, clear=True, save=False)
        torch.testing.assert_close(initial, repeat, rtol=0, atol=0)
        torch.testing.assert_close(cases, repeated_cases)
        score.update({"reset/"+key: value for key, value in cleared.items()})
    dest = out/f"eval_machine_{path.stem}_{w.eval_seed}_{schedule.stage}_{schedule.ticks}"
    dest.mkdir(exist_ok=True)
    summary = dict(history=history, checkpoint=path.name, seed=w.eval_seed, worlds=env.n,
                   drive_session=DRIVE_SESSION, lift=schedule.stage, horizon=env.limit,
                   successes=score["successes"], paired=None)
    np.savez(dest/"live.npz", **clip)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
