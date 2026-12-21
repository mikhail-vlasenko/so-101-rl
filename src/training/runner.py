"""Train the wrist actor and critic over complete, synchronized rollouts."""
from time import perf_counter

START = perf_counter()

import copy
import json

import torch

from src.metrics.episodes import scalars
from src.policy.checkpoint import load_weights, save_config
from src.policy.model import policy
from src.policy.segmentation import Segmentation
from src.sim.env import ConstraintOverflow, LiftEnv, setup
from src.training.curriculum import Curriculum, apply_level, progress, validate


def train(out, cfg):
    from src.training.ppo import PPO, SuccessMemory

    w = cfg.lift
    validate(w)
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.episode_ticks is not None and (type(w.episode_ticks) is not int or w.episode_ticks < w.horizon):
        raise ValueError("lift.episode_ticks must cover the short horizon")
    out.mkdir(parents=True, exist_ok=False)
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg) if w.curriculum.enabled else cfg)
    if w.curriculum.enabled and not env.sort:
        apply_level(env, w, 0.)
    env.reset()
    net = policy(env)
    print("policy_parameters", sum(p.numel() for p in net.parameters()))
    if env.desk and (not w.alignment or w.hiwonder.segmentation_weight < 0):
        raise ValueError("Desk training needs alignment and nonnegative mask weight")
    critic_init = "scratch"
    if w.init_checkpoint is not None:
        critic_init = net.initialize(load_weights(w.init_checkpoint),
                                     spread_multiplier=w.ppo.init_spread_multiplier,
                                     reset_spread=w.ppo.reset_spread)
    elif w.ppo.init_spread_multiplier != 1. or w.ppo.reset_spread:
        raise ValueError("init_spread_multiplier requires a checkpoint, as does reset_spread")
    weight = w.hiwonder.segmentation_weight if env.desk else 0.
    # Initialize even for zero weight to match the ablation RNG stream.
    decoder = Segmentation(net).cuda().to(memory_format=torch.channels_last) if env.desk else None
    if w.init_decoder is not None:
        if not weight:
            raise ValueError("Loading a mask decoder requires segmentation supervision")
        decoder.load_state_dict(load_weights(w.init_decoder))
    save_config(out, w, critic_init)
    params = list(net.parameters())
    if weight:
        params.extend(decoder.parameters())
    opt = torch.optim.Adam(params, lr=w.ppo.lr, fused=True)
    curiosity = None
    if env.drawer and w.drawer.curiosity.method != "none":
        from src.training.curiosity import Curiosity
        from src.training.visual_curiosity import METHODS, VisualCuriosity
        if w.drawer.curiosity.horizon > env.limit:
            raise ValueError("Prediction horizon must fit inside the episode")
        if w.drawer.curiosity.method in METHODS:
            curiosity = VisualCuriosity(w.drawer.curiosity, net.logstd.device, w.seed, net)
        elif net.sensors_only:
            raise ValueError("Sensor-only PPO excludes simulator-based bonuses")
        else:
            curiosity = Curiosity(w.drawer.curiosity, net.logstd.device, w.seed)
    penalty = w.drawer.parent_kl if env.drawer else 0.
    if penalty < 0 or (penalty and w.init_checkpoint is None):
        raise ValueError("A positive parent KL requires a transferred drawer policy")
    memory = None
    if w.drawer.success_replay:
        if not env.drawer or net.sensors_only or w.ppo.rehearsal.updates:
            raise ValueError("Success replay requires a privileged drawer critic without return rehearsal")
        memory = SuccessMemory("actor", w.ppo.gamma, w.ppo.rehearsal.episodes, w.seed)
    if w.drawer.ramp_masks and (not env.drawer or not weight):
        raise ValueError("A drawer mask ramp needs a positive final segmentation weight")
    learner = PPO(net, w.ppo, curiosity, memory_weight=w.machine.memory_weight if env.machine else 0.,
                  parent_kl=penalty, success_memory=memory)
    curriculum = Curriculum(w) if w.curriculum.enabled else None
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
    easy_fraction = None
    with (out / 'train.jsonl').open('w') as log:
        while True:
            fraction = progress(w, iteration, steps, elapsed, longest)
            if fraction is None:
                break
            next_iteration = iteration+1
            if curriculum:
                env.easy_count = curriculum.easy_count(next_iteration)
                next_level = curriculum.level(next_iteration)
                if env.sort:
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
            lr = w.ppo.lr + (w.ppo.final_lr-w.ppo.lr)*fraction
            opt.param_groups[0]["lr"] = lr
            learner.parent_kl = penalty*(1-fraction)
            mask_weight = weight*fraction if w.drawer.ramp_masks else weight
            stats = learner.update(opt, batch, decoder, mask_weight)
            del batch
            if env.sort:
                metrics.update(env.sort.metrics(env))
            metrics.update(stats)
            metrics_row = scalars(metrics)
            if env.drawer:
                metrics_row["mask_weight"] = mask_weight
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
            if curriculum and env.sort:
                level = next_level
                metrics_row.update(curriculum.sort_position(level))
                rate = curriculum.observe_trays(iteration, metrics_row)
                if rate is not None:
                    metrics_row["rolling_success"] = rate
                promoted = iteration == curriculum.passed_at
            elif curriculum:
                level = next_level
                k = env.easy_count
                easy_fraction = k/w.worlds
                metrics_row["easy_fraction"] = easy_fraction
                if k:
                    metrics_row["easy_success"] = env.success[:k].float().mean().item()
                if k < w.worlds:
                    metrics_row["workspace_success"] = env.success[k:].float().mean().item()
                metrics_row["curriculum_level"] = level
                metrics_row.update(curriculum.position(easy_fraction, level))
                rate = curriculum.observe(iteration, metrics_row["success"])
                if rate is not None:
                    metrics_row["rolling_success"] = rate
                promoted = iteration in (curriculum.easy_passed_at, curriculum.passed_at)
                if promoted:
                    ramp = "workspace starts" if env.easy_count else "reward and DR"
                    print(f"Ramping {ramp} after update {iteration} "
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
        summary = dict(easy_passed_at=curriculum.easy_passed_at, final_easy_fraction=easy_fraction,
                       passed_at=curriculum.passed_at, final_level=level,
                       full_target_reached=level == 1., updates=iteration, steps=steps)
        (out/"curriculum.json").write_text(json.dumps(summary, indent=2)+"\n")
        print("Curriculum", summary, flush=True)
    if iteration:
        print(record, flush=True)
    else:
        print("Budget expired before a usable rollout. Saved unchanged weights.", flush=True)
