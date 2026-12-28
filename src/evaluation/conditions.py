"""Matched action draws and common held-out episode summaries."""
import math

import torch

from src.metrics.episodes import Episodes, scalars


class ActionNoise:
    """Independent of simulator RNGs. Use the same AR(1) process as collection."""
    def __init__(self, env, net, ticks):
        device = env.q.device
        generator = torch.Generator(device=device).manual_seed(env.w.eval_seed+env.w.seed)
        self.draws = iter(torch.randn(ticks, *env.actions.shape, device=device, generator=generator))
        self.rho = net.rho
        self.previous = None

    def sample(self, mean, std):
        z = next(self.draws)
        if self.previous is not None:
            z = self.rho*self.previous + math.sqrt(1-self.rho**2)*z
        self.previous = z
        return mean + std*z


def worst_group(scores, groups):
    """Report the denominator too. Omit comparisons with a missing group."""
    if len(groups) < 2 or any(not mask.any() for mask in groups.values()):
        return {}
    name = min(groups, key=lambda k: scores[groups[k]].float().mean().item())
    group = groups[name]
    return dict(worst_group=name, worst_group_n=int(group.sum()),
                worst_group_success=scores[group].float().mean().item())


def start_groups(env):
    if env.machine:
        if env.machine.c.single_tray:
            return dict(left=env.machine.source == 0, right=env.machine.source == 1)
        return {f"case_{i}": env.machine.case == i for i in range(8)}
    if env.drawer:
        # Split the starting wrist positions at the handle's center line.
        return dict(left=env.ee[:, 1] >= 0, right=env.ee[:, 1] < 0)
    axis = env.half == env.xyz[:, 2:3]
    return dict(tall=axis[:, 0], side=axis[:, 1], flat=axis[:, 2])


class Condition:
    """Only collect the primary unassisted trials, never video interventions."""
    def __init__(self):
        self.episodes = Episodes()

    def start(self, env):
        self.limit = env.w.episode_ticks or env.w.horizon
        self.initial = env.q.clone(), env.half.clone()
        if env.machine:
            self.initial += (env.machine.case.clone(),)
        self.groups = start_groups(env)

    def record(self, env, action, *, done_prob=None, done_truth=None):
        if env.tick <= self.limit:
            self.episodes.record(env, action, done_prob=done_prob, done_truth=done_truth)

    def finish(self, env, first, end):
        stats = self.episodes.score(env, first, end, self.limit)
        self.scores = scalars(stats)
        self.scores.update(worst_group(first <= self.limit, self.groups))
        self.episodes.rows.clear()
        self.episodes.done_rows.clear()

    def pair(self, sampled):
        for a, b in zip(self.initial, sampled.initial, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        return dict(mean=self.scores, sample=sampled.scores)
