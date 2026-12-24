"""Evaluate saved checkpoints and publish the held-out results and replay data."""
import copy
import json

import numpy as np
from omegaconf import OmegaConf

from real.twin.constants import DRIVE_SESSION
from src.evaluation.conditions import Condition
from src.evaluation.machine import evaluate_machine
from src.evaluation.metrics import by_start, compare, report
from src.evaluation.replay import paired_scores
from src.evaluation.rollout import rollout
from src.metrics.wandb import log_evaluation
from src.policy.checkpoint import load_weights, saved_config
from src.policy.model import policy
from src.sim.env import LiftEnv, setup
from src.tasks import drawer, sponge_machine
from src.training.curriculum import apply_level


def evaluate(out, overrides, checkpoint=None, lift=None, *, nominal=False):
    cfg = saved_config(out)
    machine = sponge_machine.enabled(cfg.lift)
    sorting = "sort" in cfg.lift
    if sorting and (nominal or lift == "recovery" or any(
            key.split("=", 1)[0] != "lift.eval_seed" for key in overrides)):
        raise ValueError("Sort evaluation pairs fixed-sensor scenes and only accepts lift.eval_seed")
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
    if sorting:
        from src.evaluation.sort import evaluate_sort
        evaluate_sort(out, env, net, checkpoints, progress)
        log_evaluation(out)
        return
    if machine:
        evaluate_machine(out, env, net, checkpoints, progress, stage)
        log_evaluation(out)
        return
    history = []
    for path in checkpoints:
        net.load_state_dict(load_weights(path))
        last = path == checkpoints[-1]
        condition = Condition() if last and lift == "policy" else None
        live = rollout(env, net, "live", False, save=last, lift=lift, condition=condition)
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
    if condition is not None:
        scores = paired_scores(env, net, live=condition)
        for key in ("conditions", "episode_ticks", "short_ticks"):
            summary[key] = scores[key]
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
    log_evaluation(out)
