"""Replay the three Workbench instructions on identical held-out starts.

A side-biased policy can get half the tray instructions right. Count scenes
where both requested placements succeed, as well as each marginal success.
"""
import json

import torch

from real.twin.constants import DRIVE_SESSION
from src.evaluation.rollout import reset_trial
from src.policy.checkpoint import load_weights
from src.workbench.sort import GOALS


@torch.no_grad()
def trial(env, net):
    task = env.sort
    wins, mistakes, limits = [], [], []
    scores = {}
    for i, goal in enumerate(GOALS):
        reset_trial(env)
        if i == 0:
            initial = env.q.clone()
            swap = task.swap.clone()
        else:
            torch.testing.assert_close(env.q, initial, rtol=0, atol=0)
            torch.testing.assert_close(task.swap, swap)
        task.instruct(torch.full_like(task.goal, i))
        actor = net.episode()
        for _ in range(env.limit):
            action = actor.mean(env.rgb, env.observe()[0])
            env.step(action.masked_fill(env.done[:, None], 0.))
        env.check()
        name = goal.destination or goal.relation
        scores[name+"_success"] = env.success.float().mean().item()
        scores[name+"_lift"] = task.picked.float().mean().item()
        wins.append(env.success)
        limits.append(env.overflow != 0)
        if goal.destination:
            mistakes.append(task.wrong)
    scores["successes"] = int(torch.stack(wins).sum())
    scores["success"] = scores["successes"]/(len(GOALS)*env.n)
    scores["both_trays"] = torch.stack(wins[1:]).all(0).float().mean().item()
    scores["all_goals"] = torch.stack(wins).all(0).float().mean().item()
    scores["wrong_tray"] = torch.stack(mistakes).float().mean().item()
    scores["solver_limit"] = torch.stack(limits).float().mean().item()
    return scores


def evaluate_sort(out, env, net, checkpoints, progress):
    history = []
    for path in checkpoints:
        net.load_state_dict(load_weights(path))
        score = trial(env, net)
        elapsed = 0.
        if path.stem != "initial":
            index = -1 if path.stem == "final" else int(path.stem[4:])-1
            elapsed = progress[index]["seconds"]
        score.update(seconds=elapsed, checkpoint=path.name)
        history.append(score)
        print(path.name, score, flush=True)
    seed = env.w.eval_seed
    dest = out/f"eval_sort_{path.stem}_{seed}"
    dest.mkdir(exist_ok=True)
    summary = dict(history=history, checkpoint=path.name, seed=seed, worlds=len(GOALS)*env.n,
                   starts=env.n, drive_session=DRIVE_SESSION, lift="Workbench sort", horizon=env.limit,
                   successes=score["successes"], paired=None, dr_scale=0.)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
