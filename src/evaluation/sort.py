"""Replay all Workbench instructions on identical held-out starts.

A side-biased policy can get half the tray instructions right. Count scenes
where both requested placements succeed, as well as each marginal success.
"""
import json

import torch

from real.twin.constants import DRIVE_SESSION
from src.evaluation.conditions import ActionNoise, Condition
from src.evaluation.rollout import reset_trial
from src.metrics.episodes import first_event
from src.policy.checkpoint import load_weights


@torch.no_grad()
def trial(env, net, *, sample=False):
    task = env.sort
    wins, mistakes, limits = [], [], []
    scores = {}
    condition = Condition()
    first, end = [], []
    for i, goal in enumerate(task.goals):
        reset_trial(env)
        if i == 0:
            condition.start(env)
            swap = task.swap.clone()
            condition.initial += (swap,)
        else:
            torch.testing.assert_close(env.q, condition.initial[0], rtol=0, atol=0)
            torch.testing.assert_close(task.swap, swap)
        task.instruct(torch.full_like(task.goal, i))
        actor = net.episode()
        noise = ActionNoise(env, net, env.limit) if sample else None
        won, done = [], []
        for _ in range(env.limit):
            action, logstd = actor.distribution(env.rgb, env.observe()[0])
            if noise:
                action = noise.sample(action, logstd.exp())
            env.step(action.masked_fill(env.done[:, None], 0.))
            condition.record(env, action)
            won.append(env.success)
            done.append(env.done)
        first.append(first_event(torch.stack(won)))
        end.append(first_event(torch.stack(done)))
        env.check()
        name = task.names[i]
        scores[name+"_success"] = env.success.float().mean().item()
        scores[name+"_lift"] = task.picked.float().mean().item()
        wins.append(env.success)
        limits.append(env.overflow != 0)
        if goal.destination:
            mistakes.append(task.wrong)
    # All instructions see identical starts. Keep the shared scorer's
    # per-tick weighting across all trials, including wrong-tray terminals.
    count = len(task.goals)
    condition.episodes.pool_repeats(env.limit, count)
    ids = torch.arange(count, device=swap.device).repeat_interleave(env.n)
    if task.direct:
        condition.groups = {name: ids == i for i, name in enumerate(task.names)}
    else:
        layouts = swap.repeat(count)
        condition.groups = {
            f"{name}_{layout}": (ids == i) & (layouts == side)
            for i, name in enumerate(task.names) for side, layout in enumerate(("original", "swapped"))
        }
    condition.finish(env, torch.cat(first), torch.cat(end))
    scores["successes"] = int(torch.stack(wins).sum())
    scores["success"] = condition.scores["success"]
    scores["short"] = condition.scores["short"]
    placements = torch.stack([win for win, goal in zip(wins, task.goals, strict=True) if goal.destination])
    if not task.direct:
        for side, layout in enumerate(("original", "swapped")):
            scores[layout+"_success"] = placements[:, swap == side].float().mean().item()
    scores["both_trays"] = placements.all(0).float().mean().item()
    scores["all_goals"] = torch.stack(wins).all(0).float().mean().item()
    scores["wrong_tray"] = torch.stack(mistakes).float().mean().item()
    scores["solver_limit"] = torch.stack(limits).float().mean().item()
    return scores, condition


def evaluate_sort(out, env, net, checkpoints, progress):
    history = []
    for path in checkpoints:
        net.load_state_dict(load_weights(path))
        score, mean = trial(env, net)
        elapsed = 0.
        if path.stem != "initial":
            index = -1 if path.stem == "final" else int(path.stem[4:])-1
            elapsed = progress[index]["seconds"]
        score.update(seconds=elapsed, checkpoint=path.name)
        history.append(score)
        print(path.name, score, flush=True)
    sampled_scores, sampled = trial(env, net, sample=True)
    score["sample_both_trays"] = sampled_scores["both_trays"]
    score["sample_all_goals"] = sampled_scores["all_goals"]
    seed = env.w.eval_seed
    dest = out/f"eval_sort_{path.stem}_{seed}"
    dest.mkdir(exist_ok=True)
    summary = dict(history=history, checkpoint=path.name, seed=seed, worlds=len(env.sort.goals)*env.n,
                   conditions=dict(dr_off=mean.pair(sampled)), episode_ticks=env.limit,
                   short_ticks=env.w.horizon, starts=env.n, drive_session=DRIVE_SESSION, lift="Workbench sort", horizon=env.limit,
                   successes=score["successes"], paired=None, dr_scale=0.)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
