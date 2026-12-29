"""Replay all Workbench instructions on identical held-out starts.

A side-biased policy can get half the tray instructions right. Count scenes
where both requested placements succeed, as well as each marginal success.
"""
import json

import torch
import warp as wp

from real.twin.constants import DRIVE_SESSION
from src.evaluation.conditions import ActionNoise, Condition
from src.evaluation.rollout import reset_trial
from src.metrics.episodes import first_event
from src.policy.checkpoint import load_weights


@torch.no_grad()
def trial(env, net, *, sample=False):
    task = env.sort
    wins, mistakes, limits, wrong_objects = [], [], [], []
    scores = {}
    condition = Condition()
    first, end = [], []
    for i, goal in enumerate(task.goals):
        reset_trial(env)
        if i == 0:
            condition.start(env)
            swap = task.swap.clone()
            condition.initial += (swap,)
            if task.pair:
                order = task.pair.order.clone()
                condition.initial += (order, task.centers.clone())
        else:
            torch.testing.assert_close(env.q, condition.initial[0], rtol=0, atol=0)
            torch.testing.assert_close(task.swap, swap)
            if task.pair:
                torch.testing.assert_close(task.pair.order, order)
                torch.testing.assert_close(task.centers, condition.initial[4])
        task.instruct(env, torch.full_like(task.goal, i))
        if task.loaded_place.any():
            q, raw = task.apply_loaded(env, env.q[:, env.joints], env.raw, force=True)
            wp.to_torch(env.d.act).copy_(q)
            wp.to_torch(env.d.ctrl).copy_(q)
            env.drive.reset(q, raw)
            env.capture_image()
            condition.initial += (env.q.clone(),)
        elif task.controls and not task.is_chain:
            # Only the requested device changes to its opposite endpoint.
            # Refresh RGB before the first control tick.
            env.render()
            env.capture_image()
            condition.initial += (env.q.clone(),)
        actor = net.episode()
        noise = ActionNoise(env, net, env.limit) if sample else None
        won, done = [], []
        for _ in range(env.limit):
            done_truth = env.done_target if net.done is not None else None
            action, logstd = actor.distribution(env.rgb, env.observe()[0])
            if noise:
                action = noise.sample(action, logstd.exp())
            env.step(action.masked_fill(env.done[:, None], 0.))
            condition.record(env, action,
                             done_prob=actor.done_prob if net.done is not None else None,
                             done_truth=done_truth)
            won.append(env.success)
            done.append(env.done)
        first.append(first_event(torch.stack(won)))
        end.append(first_event(torch.stack(done)))
        env.check()
        name = task.names[i]
        scores[name+"_success"] = env.success.float().mean().item()
        if task.is_chain:
            scores[name+"_stage1"] = (task.max_stage >= 1).float().mean().item()
        elif goal.relation == "touch":
            scores[name+"_contact"] = task.tapped.float().mean().item()
        elif goal.relation in ("hold", "inside"):
            scores[name+"_lift"] = task.picked.float().mean().item()
        elif goal.relation != "drop":
            scores[name+"_touch"] = task.controls.touched.float().mean().item()
        if task.pair and not task.is_chain:
            wrong_objects.append(task.wrong_object)
            scores[name+"_wrong_object"] = task.wrong_object.float().mean().item()
            for side, slot in enumerate(("near", "far")):
                scores[name+"_sponge_"+slot] = env.success[order == side].float().mean().item()
        wins.append(env.success)
        limits.append(env.overflow != 0)
        if not task.is_chain and goal.destination:
            mistakes.append(task.wrong)
    # All instructions share the arm and loose object starts. Keep the scorer's
    # per-tick weighting across all trials, including wrong-tray terminals.
    count = len(task.goals)
    condition.episodes.pool_repeats(env.limit, count)
    ids = torch.arange(count, device=swap.device).repeat_interleave(env.n)
    if task.pair:
        slots = order.repeat(count)
        condition.groups = {
            f"{name}_sponge_{slot}": (ids == i) & (slots == side)
            for i, name in enumerate(task.names) for side, slot in enumerate(("near", "far"))
        }
    elif task.direct:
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
    outcomes = torch.stack(wins)
    if task.is_chain:
        scores["all_goals"] = outcomes.all(0).float().mean().item()
        scores["solver_limit"] = torch.stack(limits).float().mean().item()
        return scores, condition
    placements = torch.stack([win for win, goal in zip(wins, task.goals, strict=True) if goal.relation == "inside"])
    if not task.direct:
        for side, layout in enumerate(("original", "swapped")):
            scores[layout+"_success"] = placements[:, swap == side].float().mean().item()
    scores["all_placements"] = placements.all(0).float().mean().item()
    if not task.pair:
        scores["both_trays"] = scores["all_placements"]
    else:
        scores["wrong_object"] = torch.stack(wrong_objects).float().mean().item()
        scores["seen_success"] = outcomes[task.allowed].float().mean().item()
        seen = [i for i in task.allowed if task.goals[i].relation == "inside"]
        scores["seen_placement_success"] = outcomes[seen].float().mean().item()
        scores["all_seen_placements"] = outcomes[seen].all(0).float().mean().item()
        for i, name in enumerate(task.names):
            if i not in task.allowed:
                scores["held_out_goal"] = name
                scores["held_out_success"] = scores[name+"_success"]
                scores["generalization_gap"] = scores["seen_placement_success"]-scores["held_out_success"]
        for side, slot in enumerate(("near", "far")):
            scores["sponge_"+slot+"_success"] = outcomes[:, order == side].float().mean().item()
    scores["all_goals"] = outcomes.all(0).float().mean().item()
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
    if not env.sort.pair:
        score["sample_both_trays"] = sampled_scores["both_trays"]
    elif "held_out_success" in sampled_scores:
        score["sample_held_out_success"] = sampled_scores["held_out_success"]
    score["sample_all_goals"] = sampled_scores["all_goals"]
    seed = env.w.eval_seed
    dest = out/f"eval_sort_{path.stem}_{seed}"
    dest.mkdir(exist_ok=True)
    summary = dict(history=history, checkpoint=path.name, seed=seed, worlds=len(env.sort.goals)*env.n,
                   conditions=dict(dr_off=mean.pair(sampled)), episode_ticks=env.limit,
                   short_ticks=env.w.horizon, starts=env.n, drive_session=DRIVE_SESSION, lift="Workbench sort", horizon=env.limit,
                   successes=score["successes"], paired=None, dr_scale=0.)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
