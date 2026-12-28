"""Paired evaluations, including a 150 Hz hold audit.

A shift occurs after shift_tick complete control intervals. Exclude a start
from all four paired conditions if it has touched the arm by the intervention
or if placing the sponge at its new position would intersect the arm.
"""
import torch
import warp as wp

from src.evaluation.metrics import grasp_events, hold_events, jaw_events
from src.evaluation.recovery import Recovery
from src.policy.model import policy_rgb


def reset_trial(env):
    """Restart all independent environment streams before each paired rollout."""
    seed = env.w.eval_seed
    torch.manual_seed(seed)
    if env.dynamics:
        env.dynamics.seed(seed)
    if env.noise_model:
        env.noise_model.generator.manual_seed(seed)
    if env.latency:
        env.latency.seed(seed)
    env.reset()


@torch.no_grad()
def rollout(env, net, mode, shift, save=False, lift=None, *, reset_memory=False, condition=None):
    w = env.w
    if env.machine:
        raise ValueError("Use src.evaluation.machine.trial to score a transfer")
    if env.drawer and (shift or lift == "recovery"):
        raise ValueError("Drawer evaluation excludes sponge teleports and scripted recovery")
    reset_trial(env)
    if condition is not None:
        condition.start(env)
    horizon = w.horizon if lift is None else env.lift_steps
    actor = net if reset_memory else net.episode()
    if lift == "recovery":
        actor = Recovery(actor, env)
    initial = env.q.clone()
    initial_ee = env.ee.clone()
    direction = (torch.arange(env.n, device=env.q.device) % 2)*2-1
    frames, controls, qpos = [], [], []
    observed, hits, grips, heights, floor = [], [], [], [], []
    peaks, impulses, substep_floor, jaws = [], [], [], []
    drawer_positions = []
    if mode == "constant":
        fixed = env.rgb[:1].clone().expand_as(env.rgb)
    for i in range(horizon):
        if i == w.shift_tick:
            if mode == "frozen":
                fixed = env.rgb.clone()
            if shift:
                env.xyz[:, 0] += direction*w.shift_m
                # The already delivered exposure must predate the intervention.
                if not env.latency:
                    env.render()
                    env.capture_image()
        image = env.rgb
        if mode == "constant" or (mode == "frozen" and i >= w.shift_tick):
            image = fixed
        state, _ = env.observe()
        if save:
            view = policy_rgb(image, w.input_mode)
            frames.append((view*255).round().byte())
            qpos.append(env.q.clone())
        done_truth = env.done_target if condition is not None and net.done is not None else None
        action = actor.mean(image, state)
        env.step(action)
        if condition is not None:
            condition.record(env, action,
                             done_prob=actor.done_prob if net.done is not None else None,
                             done_truth=done_truth)
        if env.drawer:
            drawer_positions.append(env.drawer.position.clone())
        if save:
            controls.append(wp.to_torch(env.applied).clone())
        hit, grip, high = env.substeps()
        if lift:
            jaws.append(env.q[:, env.joints[-1:]].squeeze(1))
        floor.append(env.table_contact)
        substep_floor.append((wp.to_torch(env.flag_buffer) & 16) != 0)
        peaks.append(env.table_peak_n)
        impulses.append(env.table_impulse_ns)
        hits.append(hit)
        grips.append(grip)
        heights.append(high)
        observed.append(torch.cat([env.xyz, env.ee, env.grasp[:, None], env.free[:, None]], 1))
    env.check()
    obs = torch.stack(observed)
    hit, grip, high = map(torch.cat, (hits, grips, heights))
    t = w.shift_tick*env.steps
    valid = ~hit[:t+1].any(0)
    first_hold, _, final = hold_events(high, w.hold_ticks*env.steps)
    success = first_hold <= len(high)
    if condition is not None:
        tick = (first_hold+env.steps-1)//env.steps
        condition.finish(env, tick, tick)
    first, drops = grasp_events(grip, high, first_hold, env.steps)
    # Horizontal movement while supported, excluding the imposed teleport.
    xy = obs[:, :, :2]
    base = initial[:, env.cube_index:env.cube_index+2]
    delta = torch.diff(xy, dim=0, prepend=base[None])
    if shift:
        delta[w.shift_tick, :, 0] -= direction*w.shift_m
    if env.drawer:
        # Do not charge a sponge riding on the moving support for sliding.
        travel = torch.stack(drawer_positions)
        delta[:, :, 0] += torch.diff(travel, dim=0, prepend=torch.zeros_like(travel[:1]))
    slide = (delta.norm(dim=2)*(obs[:, :, 7] == 0)).sum(0)
    contact_ticks = torch.stack(floor)
    samples = torch.stack(substep_floor)
    touched_table = contact_ticks.any(0)
    result = dict(valid=valid, success=success, first=first, drop=drops,
                  pinch=grip.any(0), sampled=env.success, final=final,
                  slide_mm=slide*1000, peak_mm=obs[:, :, 2].amax(0)*1000,
                  floor=touched_table, success_no_floor=success & ~touched_table,
                  floor_ticks=contact_ticks.sum(0),
                  floor_before_sponge=(samples.flatten(0, 1) & ~hit.cummax(0).values).any(0),
                  missed_ticks=(contact_ticks & ~samples[:, -1]).sum(0),
                  table_peak_n=torch.stack(peaks).amax(0),
                  table_impulse_ns=torch.stack(impulses).sum(0),
                  solver_limit=env.overflow != 0)
    if env.drawer:
        result.update(handle_touch=env.drawer.touched, drawer_open=env.drawer.opened,
                      drawer_peak_mm=env.drawer.peak*1000)
    if lift:
        if w.episode_ticks is not None:
            if w.episode_ticks > horizon:
                raise ValueError("Lift audit must cover the training deadline")
            result["by_deadline"] = first_hold <= w.episode_ticks*env.steps
        # Audit physical empty closures independently of the optional controller.
        result["empty_tick"], result["retry_tick"] = jaw_events(
            torch.stack(jaws), grip, w.recovery.empty_rad)
        result["short"] = success & (first_hold <= w.horizon*env.steps)
        result["floor_short"] = contact_ticks[:w.horizon].any(0)
        if lift == "recovery":
            result["reopened"] = actor.attempts > 0
            result["reopens"] = actor.attempts
            result["won_without_reopen"] = success & (actor.attempts == 0)
    result["hold_time"] = torch.where(success, first_hold*env.model.opt.timestep, -1.)
    if save:
        result.update(q=torch.stack(qpos), rgb=torch.stack(frames),
                      ctrl=torch.cat(controls), final_q=env.q.clone())
        if env.lighting:
            result.update(light_dir=env.lighting.direction, diffuse=env.lighting.diffuse,
                          table_rgb=env.lighting.table)
    result.update(initial=initial, initial_ee=initial_ee, half=env.half.clone(), obs=obs, sign=direction)
    return {name: x.cpu().numpy() for name, x in result.items()}
