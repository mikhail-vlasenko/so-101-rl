"""Sustained lift objective shared by open-table and drawer retrieval."""
import torch


def hold_progress(streak, high, required):
    """Include holds completed mid-tick, even if contact breaks before the end."""
    steps = high.size(0)
    if required < steps:
        raise ValueError("A hold must last at least one control interval")
    prefix = high.int().cumprod(0, dtype=torch.int).sum(0, dtype=torch.int)
    won = streak + prefix >= required
    suffix = high.flip(0).int().cumprod(0, dtype=torch.int).sum(0, dtype=torch.int)
    return torch.where(prefix == steps, streak + steps, suffix), won


def dense_ceiling(r):
    """Alignment pays only before grasping. Grip and lift can pay together."""
    if min(r.reach, r.grip, r.lift, r.narrow, r.effort, r.slide_per_m) < 0 or r.span_m <= 0:
        raise ValueError("Early termination requires nonnegative weights and a positive jaw span")
    return r.reach + max(r.grip+r.lift, r.narrow)


def high_grasp(env, grip, free, height):
    high = grip & free & (height >= env.height)
    if env.drawer:
        high &= env.drawer.unlocked
    return high


def slide_origin(env):
    """Snapshot the sponge position before the step, relative to its support."""
    if not env.w.reward.slide_per_m:
        return None
    xy = env.xyz[:, :2].clone()
    if env.drawer:
        xy[:, 0] += env.drawer.position
    return xy


def step(env, dist2, before_xy):
    """Update the hold timer and pay a single bonus on the first successful tick."""
    r = env.w.reward
    z = env.xyz[:, 2]
    if env.terminate or env.drawer:
        env.streak, held = hold_progress(env.streak, env.substeps()[2], env.required)
    else:
        high = high_grasp(env, env.grasp, env.free, z)
        env.streak = (env.streak+1)*high
        held = env.streak >= env.required
    won = held & ~env.success
    env.success = env.success | won
    reach = torch.exp(-dist2 / r.reach_width**2)
    lift = ((z-env.base_z)/(env.height-env.base_z)).clamp(0, 1)
    reward = r.reach*reach + r.grip*env.grasp + r.lift*env.grasp*env.free*lift
    if env.drawer:
        reward *= env.drawer.unlocked
    reward = reward + r.success*won - r.effort*env.actions.square().sum(1)
    reward -= r.table*env.table_contact + r.table_per_n*env.table_peak_n
    if before_xy is not None:
        delta = env.xyz[:, :2]-before_xy
        if env.drawer:
            delta[:, 0] += env.drawer.position
        reward -= r.slide_per_m * delta.norm(dim=1) * ~env.free
    if r.narrow:
        # Give the wrist time to rotate before the first finger hits the sponge.
        width = 2*(env.alignment()[:, 3]+2)*0.01
        aligning = ~env.grasp & ~env.success
        if env.drawer:
            aligning &= env.drawer.unlocked
        reward += r.narrow * (1-width/r.span_m) * reach.pow(0.25) * aligning
    # A completed episode has no more live ticks. Continuing even an
    # ideal grasp must not earn extra return by delaying the terminal bonus.
    return reward - env.tick_cost if env.terminate else reward
