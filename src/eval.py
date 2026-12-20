"""Paired evaluations, including a 150 Hz hold audit.

A shift occurs after shift_tick complete control intervals. Exclude a start
from all four paired conditions if it has touched the arm by the intervention
or if placing the sponge at its new position would intersect the arm.
"""
import copy
import json

import numpy as np
from omegaconf import OmegaConf
import torch
import warp as wp

from src import drawer, sponge_machine
from src.curriculum import apply_level
from src.train import arguments, policy, policy_rgb, setup
from src.lift_env import LiftEnv, config
from src.recovery import Recovery
from src.run_config import policy_settings
from real.twin.constants import DRIVE_SESSION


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


def first_event(mask):
    """First one-based row per world, or one past the trace for no event."""
    return torch.where(mask.any(0), mask.int().argmax(0)+1, len(mask)+1)


def hold_events(high, required):
    """Continuous holds in physics substeps, including mid-tick completions.

    Return the first completion step, longest streak and end-of-trial hold.
    A later release changes retention without erasing a completed hold.
    """
    steps = torch.arange(1, len(high)+1, device=high.device, dtype=torch.int)[:, None]
    streak = steps - torch.where(high, 0, steps).cummax(0).values
    return first_event(streak >= required), streak.amax(0), streak[-1] >= required


def jaw_events(jaw, grip, empty_rad):
    """First empty closure and subsequent reopening in one-based control ticks."""
    ticks = torch.arange(1, len(jaw)+1, device=jaw.device)[:, None]
    loaded = grip.reshape(len(jaw), -1, jaw.size(1)).any(1)
    empty = first_event((jaw < empty_rad) & ~loaded)
    retry = first_event((ticks > empty) & (jaw > .1))
    return empty, retry


def sustained(mask, count):
    return mask.unfold(0, count, 1).all(-1)


@torch.no_grad()
def rollout(env, net, mode, shift, save=False, lift=None, *, reset_memory=False):
    w = env.w
    if env.machine:
        raise ValueError("Use machine_eval.trial to score a transfer")
    if env.drawer and (shift or lift == "recovery"):
        raise ValueError("Drawer evaluation excludes sponge teleports and scripted recovery")
    reset_trial(env)
    horizon = w.horizon if lift is None else env.lift_steps
    actor = net.episode() if w.memory != "feedforward" and not reset_memory else net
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
        env.step(actor.mean(image, state))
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
        impulses.append(wp.to_torch(env.table_buffer).sum(0)*env.model.opt.timestep)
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
    # First attempt ends at first release after a loaded pinch lasting a full tick.
    acquired = sustained(grip, env.steps).cummax(0).values
    release_step = first_event(acquired & ~grip[env.steps-1:]) + env.steps - 1
    first = success & (first_hold < release_step)
    # Count a drop only after an opposed lift above target. Require loss of
    # loaded contact for an entire control interval to reject momentary gaps.
    drops = (sustained(~grip, env.steps) & high.cummax(0).values[env.steps-1:]).any(0)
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


def report(result, mask):
    return {key: round(float(x[mask].mean()), 6)
            for key, x in result.items()
            if x.ndim == 1 and key not in {"sign", "hold_time", "empty_tick", "retry_tick"}}


def by_start(live, cube_index):
    xyz = live["initial"][:, cube_index:cube_index+3]
    height_axis = live["half"] == xyz[:, 2:3]
    assert (height_axis.sum(1) == 1).all()
    gap = np.linalg.norm(xyz[:, :2]-live["initial_ee"][:, :2], axis=1)
    groups = {"tall": height_axis[:, 0], "side": height_axis[:, 1], "flat": height_axis[:, 2],
              "under_5cm": gap < .05, "5_to_10cm": (gap >= .05) & (gap < .10),
              "over_10cm": gap >= .10}
    return {name: dict(n=int(mask.sum()), **report(live, mask))
            for name, mask in groups.items() if mask.any()}


def compare(trials):
    ref = trials["live"]
    eligible = np.logical_and.reduce([x["valid"] for x in trials.values()])
    assert eligible.any(), "No collision-free pre-contact shifts"
    for r in trials.values():
        np.testing.assert_array_equal(r["initial"], ref["initial"])
        np.testing.assert_array_equal(r["half"], ref["half"])
    scores = {name: report(x, eligible) for name, x in trials.items()}
    y = {name: x["success"][eligible].astype(float) for name, x in trials.items()}
    effect = y["shift_live"] - y["shift_frozen"] - y["live"] + y["frozen"]
    # Remove the ordinary motion due to freezing, project onto shift direction.
    x = {name: v["obs"][:, eligible, 3] for name, v in trials.items()}
    dx = x["shift_live"] - x["shift_frozen"] - x["live"] + x["frozen"]
    correction = (dx * ref["sign"][eligible]).mean(axis=1)*1000
    return dict(n=int(eligible.sum()), scores=scores, advantage=float(effect.mean()),
                paired_se=float(effect.std()/np.sqrt(len(effect))),
                correction_mm=correction.round(3).tolist()), eligible


def saved_config(out):
    cfg = config()
    saved = policy_settings(OmegaConf.load(out/"config.yaml"))
    if "dynamics" not in saved:
        saved.dynamics = cfg.lift.dynamics
        saved.dynamics.scale = 0.
    if "total_steps" not in saved:
        saved.total_steps = None
    if "curriculum" not in saved:
        saved.curriculum = cfg.lift.curriculum
        saved.curriculum.enabled = False
    elif "easy_start_updates" not in saved.curriculum:
        saved.curriculum.easy_start_updates = 0
    if "approach_range" not in saved.curriculum:
        saved.curriculum.approach_range = [0., 1.]
        saved.curriculum.approach_noise = saved.cube_noise
    if "init_spread_multiplier" not in saved.ppo:
        saved.ppo.init_spread_multiplier = cfg.lift.ppo.init_spread_multiplier
    if "reset_spread" not in saved.ppo:
        saved.ppo.reset_spread = False
    if "machine" in saved and "set_down" not in saved.machine.reward:
        saved.machine.reward.set_down = 0.
    if "drawer" in saved and "curiosity" not in saved.drawer:
        saved.drawer.curiosity = cfg.lift.drawer.curiosity
    if "adaptive_spread" not in saved.ppo:
        # Historical actors used one global spread per motor and independent draws.
        saved.ppo.adaptive_spread = False
        saved.ppo.noise_rho = 0.
    if "episode_ticks" not in saved:
        saved.episode_ticks = None
    if "network" not in saved:
        # Legacy checkpoints used the original fixed encoder, MLPs and single GRU.
        saved.network = cfg.lift.network
    if "input_mode" not in saved:
        saved.input_mode = "native"
    if "hiwonder" in saved and "wood_probability" not in saved.hiwonder:
        saved.hiwonder.wood_probability = 0.
    if "hiwonder" in saved and "decoy_probability" not in saved.hiwonder:
        saved.hiwonder.decoy_probability = 0.
    if "hiwonder" in saved and "raised_probability" not in saved.hiwonder:
        saved.hiwonder.raised_probability = 0.
    if "latency" not in saved:
        saved.latency = cfg.lift.latency
        saved.latency.enabled = False
    if "alignment" not in saved:
        saved.alignment = False
    if "recovery" not in saved:
        saved.recovery = cfg.lift.recovery
    if "narrow" not in saved.reward:
        saved.reward.narrow = 0.
    if "table_per_n" not in saved.reward:
        saved.reward.table_per_n = 0.
    # Historical acquisition runs had no table contact or sliding costs.
    if "table" not in saved.reward:
        saved.reward.table = 0.0
        saved.reward.slide_per_m = 0.0
    if "dr" not in saved:
        saved.dr = OmegaConf.to_container(cfg.lift.dr, resolve=True)
        saved.dr.scale = 0.0
    cfg.lift = saved
    return cfg


def evaluate(out, overrides, checkpoint=None, lift=None, *, nominal=False):
    cfg = saved_config(out)
    machine = sponge_machine.enabled(cfg.lift)
    stage = None
    if machine and (nominal or lift == "recovery"):
        raise ValueError("Machine evaluation uses the fixed scene and unassisted actions")
    for item in overrides:
        key, value = item.split("=", 1)
        if machine and key == "lift.machine.stage":
            stage = cfg.lift.machine.stage = value
            continue
        if machine and key != "lift.eval_seed":
            raise ValueError("Machine evaluation accepts only lift.eval_seed and lift.machine.stage")
        if nominal and key in {"lift.latency.enabled", "lift.dr.scale", "lift.dynamics.scale"}:
            raise ValueError("Nominal evaluation sets all delay and randomization scales")
        if key == "lift.latency.enabled":
            cfg.lift.latency.enabled = {"true": True, "false": False}[value]
            continue
        floats = {"lift.shift_m", "lift.dr.scale", "lift.dynamics.scale"}
        if key not in {"lift.shift_tick", "lift.eval_seed", *floats}:
            raise ValueError(f"Unknown evaluation override {key}")
        OmegaConf.update(cfg, key, float(value) if key in floats else int(value))
    w = cfg.lift
    assert 0 < w.shift_tick < w.horizon and w.shift_m > 0
    setup(w.eval_seed)
    if nominal and (drawer.enabled(w) or not (w.curriculum.enabled or "parent_job" in w)):
        raise ValueError("Nominal evaluation requires a staged lift run")
    env = LiftEnv(cfg, evaluation=True)
    if env.drawer:
        if lift == "recovery" or any(item.startswith("lift.shift_") for item in overrides):
            raise ValueError("Use policy-only drawer evaluation without shift overrides")
        lift = "policy"
        env.lift_steps = w.episode_ticks
    if nominal:
        apply_level(env, copy.deepcopy(w), 0.)
        w.dynamics.scale = 0.
    env.reset()
    net = policy(env).eval()
    if (out/"blend.json").is_file():
        checkpoints = [out/"final.pt"]
    else:
        checkpoints = sorted(out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
        checkpoints = [out/"initial.pt", *checkpoints, out/"final.pt"]
    if checkpoint is not None:
        checkpoints = [path for path in checkpoints if path.name == checkpoint]
        if not checkpoints:
            raise ValueError(f"No checkpoint {checkpoint} in {out}")
    progress = [json.loads(row) for row in (out/"train.jsonl").read_text().splitlines()]
    if machine:
        from src.machine_eval import evaluate_machine
        return evaluate_machine(out, env, net, checkpoints, progress, stage)
    history = []
    for path in checkpoints:
        net.load_state_dict(torch.load(path, weights_only=True))
        live = rollout(env, net, "live", False, save=path == checkpoints[-1], lift=lift)
        if path.stem == "initial":
            sec = 0
        else:
            index = -1 if path.stem == "final" else int(path.stem[4:])-1
            sec = progress[index]["seconds"]
        row = dict(seconds=round(sec, 3), **report(live, slice(None)))
        history.append(row)
        print(path.stem, row, flush=True)
    trials = {"live": live}
    if env.drawer:
        eligible = np.ones(env.n, dtype=bool)
        paired = constant = None
    else:
        trials.update(frozen=rollout(env, net, "frozen", False, lift=lift),
                      shift_live=rollout(env, net, "live", True, save=True, lift=lift),
                      shift_frozen=rollout(env, net, "frozen", True, save=True, lift=lift))
        paired, eligible = compare(trials)
        constant = report(rollout(env, net, "constant", False, lift=lift), slice(None))
    summary = dict(history=history, paired=paired, constant=constant, drive_session=DRIVE_SESSION,
                   successes=int(live["success"].sum()),
                   checkpoint=checkpoints[-1].name, seed=w.eval_seed, dr_scale=w.dr.scale,
                   dynamics=OmegaConf.to_container(w.dynamics),
                   latency=OmegaConf.to_container(w.latency),
                   nominal=nominal, lift=lift, horizon=live["q"].shape[0], worlds=env.n,
                   recovery=OmegaConf.to_container(w.recovery) if lift == "recovery" else None,
                   by_start={} if env.drawer else by_start(live, env.cube_index),
                   shift_tick=w.shift_tick, shift_m=w.shift_m)
    if paired is not None:
        print(json.dumps(paired), "constant", constant)
    dest = out/"eval_drawer" if env.drawer else out/f"eval{w.shift_tick}"
    if w.shift_m != OmegaConf.load(out/"config.yaml").shift_m:
        dest = out/f"eval{w.shift_tick}_{1000*w.shift_m:g}mm"
    if checkpoint is not None:
        dest = out/f"{dest.name}_{checkpoints[-1].stem}_{w.eval_seed}_dr{w.dr.scale:g}"
    if lift:
        dest = out/f"{dest.name}_lift_{lift}"
    if w.latency.enabled:
        dest = out/f"{dest.name}_latency"
    if w.dynamics.scale:
        dest = out/f"{dest.name}_dyn{w.dynamics.scale:g}"
    if nominal:
        dest = out/f"{dest.name}_nominal"
    dest.mkdir(exist_ok=True)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    for name, trial in trials.items():
        if name == "frozen":
            continue
        # Only selected rows need full image sequences on disk.
        chosen = np.flatnonzero(eligible)[:16]
        clip = dict(rows=chosen, rgb=trial["rgb"][:, chosen],
                    q=trial["q"][:, chosen], half=trial["half"][chosen],
                    success=trial["success"], sign=trial["sign"], hold_time=trial["hold_time"],
                    eligible=eligible, obs=trial["obs"])
        if env.lighting:
            for key in ("light_dir", "diffuse", "table_rgb"):
                clip[key] = trial[key][chosen]
        np.savez(dest/f"{name}.npz", **clip)
    replay_dir = dest if checkpoint is not None or lift or w.dynamics.scale or nominal else out
    np.savez(replay_dir/"replay.npz", q=live["initial"], half=live["half"],
             ctrl=live["ctrl"], final=live["final_q"],
             sampled=live["sampled"], success=live["success"], held=live["final"])


if __name__ == "__main__":
    args = arguments(evaluation=True)
    evaluate(args.run, args.overrides, args.checkpoint, args.lift, nominal=args.nominal)
