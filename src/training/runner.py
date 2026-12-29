"""Train the wrist actor and critic over complete, synchronized rollouts."""
from time import perf_counter

START = perf_counter()

import copy
import json

import torch

from src.metrics.episodes import scalars
from src.metrics.wandb import WandbLogger
from src.policy.checkpoint import load_weights, save_config
from src.policy.model import policy
from src.policy.segmentation import Segmentation
from src.sim.env import ConstraintOverflow, LiftEnv, setup
from src.training.curriculum import Curriculum, GoalCurriculum, apply_level, lr_fraction, progress, validate


def train(out, cfg):
    from src.training.ppo import PPO

    w = cfg.lift
    validate(w)
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.episode_ticks is not None and (type(w.episode_ticks) is not int or w.episode_ticks < w.horizon):
        raise ValueError("lift.episode_ticks must cover the short horizon")
    if "sort" in w and "study" in w.sort:
        from src.workbench.sort import goal_history
        from omegaconf import OmegaConf
        OmegaConf.update(w, "goal_history", goal_history(w), force_add=True)
    out.mkdir(parents=True, exist_ok=False)
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg) if w.curriculum.enabled else cfg)
    if w.curriculum.enabled and not env.sort:
        apply_level(env, w, 0.)
    env.reset()
    net = policy(env)
    print("policy_parameters", sum(p.numel() for p in net.parameters()))
    if w.hiwonder.segmentation_weight < 0:
        raise ValueError("Segmentation weight must be nonnegative")
    critic_init = "scratch"
    if w.init_checkpoint is not None:
        critic_init = net.initialize(load_weights(w.init_checkpoint),
                                     spread_multiplier=w.ppo.init_spread_multiplier,
                                     reset_spread=w.ppo.reset_spread)
    elif w.ppo.init_spread_multiplier != 1. or w.ppo.reset_spread:
        raise ValueError("init_spread_multiplier requires a checkpoint, as does reset_spread")
    mask_training = env.desk or (env.sort and env.sort.masks is not None)
    weight = w.hiwonder.segmentation_weight if mask_training else 0.
    # Workbench reseeds the scene and action streams below.
    decoder = Segmentation(net).cuda().to(memory_format=torch.channels_last) if mask_training else None
    if w.init_decoder is not None:
        if not weight:
            raise ValueError("Loading a mask decoder requires segmentation supervision")
        decoder.load_state_dict(load_weights(w.init_decoder))
    save_config(out, w, critic_init, goal_dim=net.goal_dim)
    params = list(net.parameters())
    if weight:
        params.extend(decoder.parameters())
    opt = torch.optim.Adam(params, lr=w.ppo.lr, fused=True)
    curiosity = None
    generic_curiosity = w.curiosity.method != "none"
    drawer_curiosity = env.drawer and w.drawer.curiosity.method != "none"
    if generic_curiosity and drawer_curiosity:
        raise ValueError("Enable either lift.curiosity or lift.drawer.curiosity, not both")
    if generic_curiosity:
        from src.training.curiosity import GatedBNRND
        if net.sensors_only:
            raise ValueError("Sensor-only PPO excludes simulator-based bonuses")
        num_groups = len(env.sort.goals) if env.sort else 1
        curiosity = GatedBNRND(w.curiosity, env.physics_state().size(1), net.logstd.device, w.seed,
                               num_groups=num_groups)
    elif drawer_curiosity:
        from src.training.curiosity import Curiosity
        from src.training.visual_curiosity import METHODS, VisualCuriosity
        if w.drawer.curiosity.horizon > env.limit:
            raise ValueError("Prediction horizon must fit inside the episode")
        if w.drawer.curiosity.method in METHODS:
            curiosity = VisualCuriosity(w.drawer.curiosity, net.logstd.device, w.seed)
        elif net.sensors_only:
            raise ValueError("Sensor-only PPO excludes simulator-based bonuses")
        else:
            curiosity = Curiosity(w.drawer.curiosity, net.logstd.device, w.seed)
    learner = PPO(net, w.ppo, curiosity, memory_weight=w.machine.memory_weight if env.machine else 0.)
    curriculum = Curriculum(w) if w.curriculum.enabled else None
    goal_curriculum = (
        GoalCurriculum(w, env.sort.mix_gate_keys)
        if curriculum and env.sort and env.sort.controls and env.sort.mix_gated else None
    )
    if env.sort:
        # Match scene and exploration draws across network widths.
        setup(w.seed)
    torch.save(net.state_dict(), out/'initial.pt')
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"startup {start-START:.3f}s", flush=True)
    elapsed = 0.
    longest = 0.
    checkpoint = 60
    iteration = 0
    steps = 0
    skipped = 0
    level = 0.
    next_progress = 0.
    with WandbLogger(out, cfg.wandb) as wb, (out / 'train.jsonl').open('w') as log:
        while True:
            fraction = progress(w, iteration, steps, elapsed, longest)
            if fraction is None:
                break
            next_iteration = iteration+1
            if curriculum:
                next_level = curriculum.level(next_iteration)
                next_progress = next_level
                if env.sort:
                    if env.sort.controls:
                        start_mix, end_mix = w.sort.mix_start, w.sort.mix_end
                        fallback = min(1., max(0., (fraction-start_mix)/(end_mix-start_mix)))
                        if goal_curriculum is not None:
                            per_goal = goal_curriculum.levels(next_iteration, fallback=fallback)
                            env.sort.goal_mix_levels = env.q.new_tensor(per_goal)
                            next_level = sum(per_goal) / len(per_goal)
                            next_progress = min(per_goal)
                        else:
                            next_level = next_progress = fallback
                    env.sort.layout_level = next_level
                elif next_level != env.randomization:
                    apply_level(env, w, next_level)
            try:
                batch, metrics = learner.collect(env)
            except ConstraintOverflow as error:
                # Discard before GAE and PPO. The next collect resets every
                # world and draws fresh starts without rewinding the RNG.
                skipped += 1
                now = perf_counter()-start
                event = dict(event="constraint_overflow", action="discard_rollout",
                             seconds=now, completed_updates=iteration, steps=steps,
                             skipped_batches=skipped, njmax=env.d.njmax, flags=error.flags,
                             affected_worlds=len(error.worlds), world_ids=error.worlds)
                message = json.dumps(event, allow_nan=False)
                print(message, flush=True)
                with (out/"overflows.jsonl").open("a") as events:
                    print(message, file=events)
                longest = max(longest, now-elapsed)
                elapsed = now
                continue
            iteration = next_iteration
            lr = w.ppo.lr + (w.ppo.final_lr-w.ppo.lr)*lr_fraction(w, iteration-1, steps)
            opt.param_groups[0]["lr"] = lr
            stats = learner.update(opt, batch, decoder, weight)
            del batch
            if env.sort:
                env.sort.observe(env)
                metrics.update(env.sort.metrics(env))
            metrics.update(stats)
            metrics_row = scalars(metrics)
            promoted = False
            if env.machine:
                task = env.machine
                metrics_row.update(task.metrics())
                rate = metrics_row["success"]
                position = task.schedule.progress
                if position is not None:
                    metrics_row["curriculum_progress"] = position
                gate = min(metrics_row["left_success"], metrics_row["right_success"]) if task.c.single_tray else rate
                promoted = task.schedule.observe(gate)
                if promoted:
                    print(f"Machine advancing to {task.schedule.stage}, delay {task.schedule.ticks}", flush=True)
            if curriculum and env.sort and env.sort.controls:
                level = next_level
                metrics_row.update(curriculum_level=level, curriculum_progress=next_progress)
                if goal_curriculum is not None:
                    newly = goal_curriculum.observe(iteration, metrics_row)
                    metrics_row["curriculum_passed_goals"] = goal_curriculum.passed_count
                    for name, rate in newly:
                        print(f"Mixing distractors for {name} after update {iteration} "
                              f"({rate:.2%})", flush=True)
                    promoted = bool(newly)
            elif curriculum and env.sort:
                level = next_level
                metrics_row.update(curriculum.sort_position(level))
                rates = tuple(metrics_row[key] for key in env.sort.gate_keys)
                rate = curriculum.observe_layout(iteration, rates)
                if rate is not None:
                    metrics_row["rolling_success"] = rate
                promoted = iteration == curriculum.passed_at
            elif curriculum:
                level = next_level
                metrics_row["curriculum_level"] = level
                metrics_row.update(curriculum.position(level))
                rate = curriculum.observe(iteration, metrics_row["success"])
                if rate is not None:
                    metrics_row["rolling_success"] = rate
                promoted = iteration == curriculum.passed_at
                if promoted:
                    print(f"Ramping reward and DR after update {iteration} "
                          f"with {rate:.2%} training success", flush=True)
            now = perf_counter()-start
            capacity = env.n*env.limit
            active = int(metrics_row["active_steps"]) if env.terminate else capacity
            steps += active
            episodes = iteration*env.n
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now, lr=lr,
                       episodes=episodes, episodes_per_second=episodes/now,
                       active_fraction=active/capacity, skipped_batches=skipped)
            row.update(metrics_row)
            record = json.dumps(row, allow_nan=False)
            print(record, file=log, flush=True)
            wb.log(row)
            if iteration <= 3 or iteration % 10 == 0:
                print(record, flush=True)
            if now >= checkpoint or promoted:
                torch.save(net.state_dict(), out/f"step{iteration}.pt")
            if now >= checkpoint:
                checkpoint += 60
            longest = max(longest, now-elapsed)
            elapsed = now
    torch.save(net.state_dict(), out/'final.pt')
    if weight:
        torch.save(decoder.state_dict(), out/'segmentation.pt')
    if curriculum:
        summary = dict(passed_at=goal_curriculum.passed_at if goal_curriculum is not None else curriculum.passed_at,
                       final_level=level, full_target_reached=(next_progress if goal_curriculum is not None else level) == 1.,
                       updates=iteration, steps=steps)
        (out/"curriculum.json").write_text(json.dumps(summary, indent=2)+"\n")
        print("Curriculum", summary, flush=True)
    if iteration:
        print(record, flush=True)
    else:
        print("Budget expired before a usable rollout. Saved unchanged weights.", flush=True)
