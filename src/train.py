"""Budgeted asymmetric TorchRL PPO from scratch or saved weights.

Run from the repository root. Import the learner only for training so that
evaluation, imitation tools and rollout scripts can load plain PyTorch weights.
"""
from time import perf_counter

START = perf_counter()

import copy
import json
import math
from pathlib import Path
import argparse

from omegaconf import OmegaConf
import torch
from torch import nn

from src import drawer
from src.lift_env import ANGLE_SCALE, ConstraintOverflow, LiftEnv, config
from src.recovery import reopening
from src.desk import add_props, enabled, mask_channels
from src.table import lift_scene
from src.temporal import TemporalTransformer


def policy_rgb(rgb, mode):
    """Effective HWC policy input before the lossless channel packing."""
    if mode == "area2":
        return nn.functional.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return rgb


class Segmentation(nn.Module):
    """Train both RGB encoders to predict visible surface coverage.

    The decoder is separate from Policy and never required by a rollout.
    """
    def __init__(self, net):
        super().__init__()
        channels = net.image[0].out_channels + net.correction.encoder[0].out_channels
        self.decoder = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, net.mask_channels, 1))

    def forward(self, net, rgb):
        pixels = net.pixels(rgb)
        first = net.image[1](net.image[0](pixels))
        enc = net.correction.encoder
        second = enc[3](enc[2](enc[1](enc[0](pixels))))
        return self.decoder(torch.cat((first, second), 1))

    def loss(self, net, rgb, labels):
        logits = self(net, rgb)
        prob = logits.sigmoid()
        dims = (0, 2, 3)
        dice = (2*(prob*labels).sum(dims)+1)/((prob+labels).sum(dims)+1)
        return 1-dice.mean()+nn.functional.binary_cross_entropy_with_logits(logits, labels)


def dense_layers(inputs, widths, activation, outputs):
    for width in widths:
        yield nn.Linear(inputs, width)
        yield activation()
        inputs = width
    yield nn.Linear(inputs, outputs)


def extra_convs(width, count):
    for _ in range(count):
        yield nn.Conv2d(width, width, 3, padding=1)
        yield nn.SiLU()


class Correction(nn.Module):
    """Learn a residual action from wrist RGB, joint feedback and the base action.

    The auxiliary branch predicts geometry from the shared features. Its
    labels never enter either actor and inference skips the prediction.
    """
    def __init__(self, size, state_dim, channels, network):
        super().__init__()
        c = network.channels
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, c, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(c, c, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(),
            *extra_convs(c, network.extra_convs),
            nn.Flatten(), nn.Linear(c*(size//4)**2, 128), nn.LayerNorm(128), nn.SiLU())
        self.control = nn.Sequential(*dense_layers(128+state_dim+6, network.control, nn.SiLU, 6))
        self.geometry = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)


class Policy(nn.Module):
    def __init__(self, w, state_dim, critic_dim):
        super().__init__()
        p = w.ppo
        self.mode = w.input_mode
        self.drawer = drawer.enabled(w)
        self.mask_channels = mask_channels(w)
        self.sensors_only = self.drawer and "sensors_only" in w.drawer and w.drawer.sensors_only
        self.raw_critic = self.drawer and "raw_critic" in w.drawer and w.drawer.raw_critic
        if self.raw_critic and (self.sensors_only or p.geometry_weight or w.hiwonder.segmentation_weight):
            raise ValueError("Raw physics critic requires disabled sensor-only mode and no auxiliary labels")
        self.terminate = w.episode_ticks is not None
        if self.mode not in ("native", "area2", "detail2"):
            raise ValueError(f"Unknown input mode {self.mode}")
        size = w.size if self.mode == "native" else w.size//2
        if w.gru and w.transformer:
            raise ValueError("Choose either GRU or transformer")
        temporal = w.gru or w.transformer
        if size % 8 or (temporal and not w.alignment):
            raise ValueError("Encoder size must be divisible by 8 and memory requires alignment")
        channels = 12 if self.mode == "detail2" else 3
        length = w.horizon if w.episode_ticks is None else w.episode_ticks
        self.sequence = length if self.terminate or temporal or self.mode != "native" else 1
        network = w.network
        if network.channels < 2 or network.channels % 2 or network.extra_convs < 0:
            raise ValueError("Use a positive even channel count and nonnegative extra_convs")
        if min(network.hidden, network.layers, *network.actor, *network.control, *network.critic) < 1:
            raise ValueError("Network widths and layer count must be positive")
        c = network.channels
        self.image = nn.Sequential(
            nn.Conv2d(channels, c//2, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(c//2, c, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(),
            *extra_convs(c, network.extra_convs),
            nn.Flatten(), nn.Linear(c*(size//8)**2, 64), nn.Tanh())
        self.actor = nn.Sequential(*dense_layers(64+state_dim, network.actor, nn.ELU, 6), nn.Tanh())
        if self.sensors_only:
            if not w.gru or p.geometry_weight:
                raise ValueError("A sensor critic needs a GRU and no geometry regression")
            critic_dim = state_dim + network.hidden
        self.critic = nn.Sequential(*dense_layers(critic_dim, network.critic, nn.ELU, 1))
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.correction = Correction(size, state_dim, channels, network) if w.alignment else None
        self.scale = p.correction_scale if w.alignment else 0.
        self.rho = p.noise_rho
        if not 0 <= self.rho < 1 or ((self.rho or p.adaptive_spread) and not temporal):
            raise ValueError("Exploration requires memory and 0 <= noise_rho < 1")
        self.spread = None
        inputs = 64+128+state_dim
        self.gru = nn.GRU(inputs, network.hidden, network.layers) if w.gru else None
        self.transformer = TemporalTransformer(inputs, network, length) if w.transformer else None
        if temporal:
            self.readout = nn.Linear(network.hidden, 6)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
        if p.adaptive_spread:
            if not 0 < p.spread_min < p.spread_max:
                raise ValueError("Expected 0 < spread_min < spread_max")
            self.bounds = math.log(p.spread_min), math.log(p.spread_max)
            # Keep paired runs' decoder initialization and RNG streams aligned.
            with torch.random.fork_rng(devices=[]):
                self.spread = nn.Sequential(nn.Linear(inputs+network.hidden, 64),
                                            nn.SiLU(), nn.Linear(64, 6))
            nn.init.zeros_(self.spread[-1].weight)
            nn.init.zeros_(self.spread[-1].bias)

    @property
    def memory(self):
        return self.transformer if self.transformer is not None else self.gru

    def episode(self):
        return Episode(self)

    def pixels(self, rgb):
        x = policy_rgb(rgb, self.mode).permute(0, 3, 1, 2)
        x = (x-.5)*2
        if self.mode == "detail2":
            # Replicated kernels then compute the original 2x2 average at init.
            x = nn.functional.pixel_unshuffle(x, 2)*.25
        return x

    def predict(self, rgb, state):
        return self.forward(rgb, state)[:3]

    def encode(self, rgb, state):
        pixels = self.pixels(rgb)
        visual = self.image(pixels)
        base = self.actor(torch.cat([visual, state], 1))
        if self.correction is None:
            return base, None, visual, None
        features = self.correction.encoder(pixels)
        delta = self.correction.control(torch.cat([features, state, base], 1))
        return base, features, visual, delta

    def forward(self, rgb, state, hidden=None, steps=1, *, positions=None):
        base, features, visual, delta = self.encode(rgb, state)
        logstd = self.logstd.expand_as(base)
        if delta is None:
            return base, None, visual, None, logstd
        if self.memory is not None:
            current = torch.cat((visual, features, state), 1)
            inputs = current
            if positions is not None:
                # Only the temporal model needs a rectangular time-major batch. Each
                # column has a valid prefix, so padding cannot affect it.
                index, total = positions
                inputs = inputs.new_zeros(total, inputs.size(1)).index_copy(0, index, inputs)
            seq, hidden = self.memory(inputs.view(steps, -1, inputs.size(1)), hidden)
            outputs = seq.flatten(0, 1)
            if positions is not None:
                outputs = outputs[index]
            delta = delta + self.readout(outputs)
            if self.spread is not None:
                offset = self.spread(torch.cat((current, outputs), 1))
                logstd = (logstd+offset).clamp(*self.bounds)
        return (base+self.scale*delta).clamp(-1, 1), features, visual, hidden, logstd

    def mean(self, rgb, state):
        return self.predict(rgb, state)[0]

    def initialize(self, weights, *, spread_multiplier=1., reset_spread=False):
        if not math.isfinite(spread_multiplier) or spread_multiplier <= 0:
            raise ValueError("Expected a finite, positive initial spread multiplier")
        if reset_spread:
            if spread_multiplier != 1.:
                raise ValueError("Choose either imported spread scaling or a fresh spread")
            weights = {k: v for k, v in weights.items() if not k.startswith("spread.")}
            weights["logstd"] = self.logstd.detach().clone()
        if self.spread is not None and "spread.0.weight" not in weights:
            for name, value in self.spread.state_dict().items():
                weights["spread."+name] = value
        if self.mode == "detail2" and weights["image.0.weight"].shape[1] == 3:
            for key in ("image.0.weight", "correction.encoder.0.weight"):
                if key in weights:
                    weights[key] = weights[key].repeat_interleave(4, dim=1)
        if self.memory is not None and "readout.weight" not in weights:
            weights.update({k: v for k, v in self.state_dict().items()
                            if k.startswith(("gru.", "transformer.", "readout."))})
        if self.correction is not None and "correction.encoder.0.weight" not in weights:
            # Preserve the old value function exactly until PPO fits the new features.
            weights["critic.0.weight"] = nn.functional.pad(weights["critic.0.weight"], (0, 8))
            for name, value in self.correction.state_dict().items():
                weights["correction."+name] = value
        if (self.sensors_only or self.raw_critic) and weights["critic.0.weight"].shape != self.critic[0].weight.shape:
            # A lift critic has different inputs in both diagnostics.
            weights.update({"critic."+k: v for k, v in self.critic.state_dict().items()})
        elif self.drawer:
            # Transfer an ordinary lift critic without disturbing the final
            # eight geometry inputs, also used as supervision by PPO.
            first = weights["critic.0.weight"]
            if first.size(1)+3 == self.critic[0].in_features:
                weights["critic.0.weight"] = torch.cat(
                    [first[:, :-8], first.new_zeros(first.size(0), 3), first[:, -8:]], 1)
        self.load_state_dict(weights)
        if spread_multiplier != 1.:
            # Scale only imported exploration parameters. Loading trained weights
            # for evaluation uses load_state_dict directly and never scales again.
            with torch.no_grad():
                self.logstd.add_(math.log(spread_multiplier))


def policy(env, *, settings=None):
    state, critic = env.observe()
    w = env.w if settings is None else settings
    if drawer.enabled(w) and "raw_critic" in w.drawer and w.drawer.raw_critic:
        critic = env.raw_value_inputs(state)
    return Policy(w, state.size(1), critic.size(1)).cuda().to(
        memory_format=torch.channels_last)


class Episode:
    """Keep recurrent state private to one rollout, including during recovery."""
    def __init__(self, net):
        self.net = net
        self.hidden = None

    def mean(self, rgb, state):
        return self.distribution(rgb, state)[0]

    def distribution(self, rgb, state):
        action, _, _, self.hidden, logstd = self.net(rgb, state, self.hidden)
        return action, logstd


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


def arguments(*, evaluation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory for this run")
    parser.add_argument("--latency", choices=("true", "false"), help="override timing simulation")
    if evaluation:
        parser.add_argument("--nominal", action="store_true",
                            help="evaluate the nominal workspace before the randomization ramp")
        parser.add_argument("--checkpoint", help="evaluate just one checkpoint in the run directory")
        parser.add_argument("--lift", choices=("policy", "recovery"),
                            help="run full lift episodes with or without empty-gripper recovery")
    else:
        parser.add_argument("--init", help="path to initial weights")
        parser.add_argument("--dr", type=float, help="observation randomization scale")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    if args.latency is not None:
        args.overrides.append("lift.latency.enabled="+args.latency)
    if not evaluation:
        if args.init is not None:
            args.overrides.append("lift.init_checkpoint="+json.dumps(args.init))
        if args.dr is not None:
            args.overrides.append(f"lift.dr.scale={args.dr}")
    return args


def transfer_checker(cfg, env, net, decoder=None):
    """Fit the two visual encoders to the original policy on paired wrist images."""
    w = cfg.lift
    if not w.checker.enabled or not w.init_checkpoint or not w.alignment:
        raise ValueError("Checker transfer needs a coarse-table alignment checkpoint and a checker")
    coarse = copy.deepcopy(cfg)
    if enabled(w):
        # The mounted 90 degree teacher sees the same pose and exposure.
        coarse.lift.hiwonder.enabled = False
    else:
        coarse.lift.checker.enabled = False
        coarse.lift.mount.enabled = False
    scene = lift_scene(coarse.lift)
    if env.desk and env.desk.props:
        add_props(scene, visible=False)
    reference = LiftEnv(coarse, scene=scene)
    teacher = copy.deepcopy(net).eval().requires_grad_(False)
    if enabled(w) and w.hiwonder.teacher is not None:
        teacher.load_state_dict(torch.load(w.hiwonder.teacher, weights_only=True))
    params = [*net.image.parameters(), *net.correction.encoder.parameters()]
    if decoder is not None:
        params.extend(decoder.parameters())
    opt = torch.optim.Adam(params, lr=w.checker.transfer_lr, fused=True)
    for batch in range(w.checker.transfer_batches):
        rows = []
        with torch.no_grad():
            env.reset()
            # Include student mistakes after the initial teacher demonstrations.
            student = torch.arange(env.n, device="cuda") < env.n*batch/w.checker.transfer_batches
            for _ in range(w.horizon):
                state, _ = env.observe()
                rgb = reference.paired_frame(env)
                action, features, base = teacher.predict(rgb, state)
                row = (env.rgb.clone(), state, action, base, features)
                if decoder is not None:
                    row += (env.desk.labels,)
                rows.append(row)
                mean = torch.where(student[:, None], net.mean(env.rgb, state), action)
                env.step(mean + torch.randn_like(mean)*net.logstd.exp())
            env.check()
            data = [torch.cat(x) for x in zip(*rows, strict=True)]
        for _ in range(w.ppo.epochs):
            errors = []
            for idx in torch.randperm(len(data[0]), device="cuda").split(w.ppo.batch):
                rgb, state, action, base, features = [x[idx] for x in data[:5]]
                pred, hidden, visual = net.predict(rgb, state)
                error = (action-pred).square().mean()
                loss = error + (visual-base).square().mean() + (hidden-features).square().mean()
                if decoder is not None:
                    loss = loss + w.hiwonder.segmentation_weight*decoder.loss(net, rgb, data[5][idx])
                opt.zero_grad(set_to_none=True)
                loss.backward(inputs=params)
                opt.step()
                errors.append(error.detach())
        print("checker transfer", batch+1, "action RMSE", torch.stack(errors).mean().sqrt().item(), flush=True)


def imitate_reopening(env, net):
    """Distill just the opening rule. Only the recurrent residual is updated.

    Mix in student trajectories to expose the teacher to off-course attempts.
    Match the original residual on all other frames to preserve approaches.
    """
    w, p = env.w, env.w.ppo
    if not (w.gru and env.terminate and w.init_checkpoint and p.batch % env.limit == 0):
        raise ValueError("Reopening needs a trained GRU and whole long episodes")
    teacher_gru = copy.deepcopy(net.gru)
    teacher_gru.flatten_parameters()
    teacher_readout = copy.deepcopy(net.readout)
    params = [*net.gru.parameters(), *net.readout.parameters()]
    opt = torch.optim.Adam(params, lr=w.reopen_lr, fused=True)
    reopen = env.origin.new_tensor(list(w.recovery.reopen_action))
    for batch in range(w.reopen_batches):
        rows = []
        with torch.no_grad():
            env.reset()
            teacher_h = student_h = None
            remaining = torch.zeros_like(env.streak)
            student = torch.arange(env.n, device="cuda") < env.n*batch/w.reopen_batches
            for _ in range(env.limit):
                state, _ = env.observe()
                base, features, visual, delta = net.encode(env.rgb, state)
                inputs = torch.cat((visual, features, state), 1)
                _, teacher_h = teacher_gru(inputs[None], teacher_h)
                _, student_h = net.gru(inputs[None], student_h)
                angles = state[:, :6]/ANGLE_SCALE + env.origin
                opening, remaining, _ = reopening(angles, remaining, w.recovery)
                # Fit the pre-clamp correction even when the student saturates
                # closed. A clamped motor loss would have zero gradient there.
                target = torch.where(opening[:, None], (reopen-base)/net.scale-delta,
                                     teacher_readout(teacher_h[0]))
                rows.append((inputs, target, ~env.success))
                residual = torch.where(student[:, None], net.readout(student_h[0]), target)
                action = base + net.scale*(delta+residual)
                env.step(action.masked_fill(env.success[:, None], 0))
            env.check()
            x, y, valid = map(torch.stack, zip(*rows, strict=True))
        losses = []
        for _ in range(p.epochs):
            for idx in torch.randperm(env.n, device="cuda").split(p.batch//env.limit):
                seq, _ = net.gru(x[:, idx])
                error = net.scale*(net.readout(seq)-y[:, idx])
                mask = valid[:, idx]
                loss = (error.square().mean(2)*mask).sum()/mask.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, p.grad_clip)
                opt.step()
                losses.append(loss.detach())
        print("reopen", batch+1, "RMSE", torch.stack(losses).mean().sqrt().item(), flush=True)


def train(out, cfg):
    from src.curriculum import Curriculum, apply_level, progress, validate
    from src.ppo import PPO

    w = cfg.lift
    validate(w)
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.episode_ticks is not None and (type(w.episode_ticks) is not int or w.episode_ticks < w.horizon):
        raise ValueError("lift.episode_ticks must cover the short horizon")
    if type(w.reopen_batches) is not int or w.reopen_batches < 0:
        raise ValueError("lift.reopen_batches must be a nonnegative integer")
    if type(w.checker.transfer_batches) is not int or w.checker.transfer_batches < 0:
        raise ValueError("lift.checker.transfer_batches must be a nonnegative integer")
    if enabled(w) and w.hiwonder.teacher is not None and not w.checker.transfer_batches:
        raise ValueError("Set lift.checker.transfer_batches to use the mounted teacher")
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(w, out / 'config.yaml', resolve=True)
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg) if w.curriculum.enabled else cfg)
    if w.curriculum.enabled:
        apply_level(env, w, 0.)
    env.reset()
    net = policy(env)
    if net.drawer and w.drawer.freeze_encoders:
        if w.init_checkpoint is None or not net.sensors_only:
            raise ValueError("Frozen lift encoders require sensor-only transfer")
        net.image.requires_grad_(False)
        net.correction.encoder.requires_grad_(False)
    print("policy_parameters", sum(p.numel() for p in net.parameters()))
    if env.desk and (not w.alignment or w.hiwonder.segmentation_weight < 0):
        raise ValueError("Desk training needs alignment and nonnegative mask weight")
    if w.init_checkpoint is not None:
        net.initialize(torch.load(w.init_checkpoint, weights_only=True),
                       spread_multiplier=w.ppo.init_spread_multiplier, reset_spread=w.ppo.reset_spread)
    elif w.ppo.init_spread_multiplier != 1. or w.ppo.reset_spread:
        raise ValueError("init_spread_multiplier requires a checkpoint, as does reset_spread")
    weight = w.hiwonder.segmentation_weight if env.desk else 0.
    # Initialize even for zero weight to match the ablation RNG stream.
    decoder = Segmentation(net).cuda().to(memory_format=torch.channels_last) if env.desk else None
    transfer_masks = env.desk is not None and w.hiwonder.transfer_masks
    if transfer_masks and not (weight and w.checker.transfer_batches):
        raise ValueError("Mask transfer needs a positive segmentation weight and paired batches")
    if w.checker.transfer_batches:
        if net.sequence != 1:
            raise ValueError("Paired teacher transfer is supported only for native feedforward policies")
        transfer_checker(cfg, env, net, decoder if transfer_masks else None)
    if w.alignment:
        groups = [dict(params=[*net.critic.parameters(), *net.correction.parameters(), net.logstd]),
                  dict(params=[*net.image.parameters(), *net.actor.parameters()])]
    else:
        groups = [dict(params=net.parameters())]
    if weight:
        groups[0]["params"].extend(decoder.parameters())
    if w.init_decoder is not None:
        if not weight:
            raise ValueError("Loading a mask decoder requires segmentation supervision")
        decoder.load_state_dict(torch.load(w.init_decoder, weights_only=True))
    if net.memory is not None:
        groups[0]["params"].extend([*net.memory.parameters(), *net.readout.parameters()])
    if net.spread is not None:
        groups[0]["params"].extend(net.spread.parameters())
    if w.reopen_batches:
        imitate_reopening(env, net)
    opt = torch.optim.Adam(groups, lr=w.ppo.lr, fused=True)
    curiosity = None
    if env.drawer and w.drawer.curiosity.method != "none":
        from src.curiosity import Curiosity
        from src.visual_curiosity import METHODS, VisualCuriosity
        if w.drawer.curiosity.horizon > env.limit:
            raise ValueError("Prediction horizon must fit inside the episode")
        if w.drawer.curiosity.method in METHODS:
            curiosity = VisualCuriosity(w.drawer.curiosity, net.logstd.device, w.seed)
        elif net.sensors_only or net.raw_critic:
            raise ValueError("This diagnostic excludes simulator-based bonuses")
        else:
            curiosity = Curiosity(w.drawer.curiosity, net.logstd.device, w.seed)
    learner = PPO(net, w.ppo, curiosity)
    if learner.reward_head is not None:
        opt.add_param_group(dict(params=learner.reward_head.parameters()))
    curriculum = Curriculum(w) if w.curriculum.enabled else None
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
    keys = ['return', 'grasp', 'high', 'success', 'peak_z']
    if env.terminate:
        keys.extend(['active_steps', 'short'])
    if env.drawer:
        keys.extend(['handle_touch', 'drawer_open', 'drawer_peak_mm'])
    if curiosity:
        keys.extend(['bonus', 'visual_signal' if isinstance(curiosity, VisualCuriosity) else 'prediction_loss'])
    keys.extend(['loss', 'std', 'kl', 'geometry_loss', 'segmentation_loss'])
    if learner.rehearsal:
        keys.extend(['imitation_mse', 'archive_return'])
    with (out / 'train.jsonl').open('w') as log:
        while True:
            fraction = progress(w, iteration, steps, elapsed, longest)
            if fraction is None:
                break
            next_iteration = iteration+1
            if curriculum:
                env.easy_count = curriculum.easy_count(next_iteration)
                next_level = curriculum.level(next_iteration)
                if next_level != env.randomization:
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
            if learner.reward_head is not None:
                opt.param_groups[-1]["lr"] = lr
            if w.alignment:
                opt.param_groups[1]["lr"] = lr*w.ppo.base_lr_ratio
            stats = learner.update(opt, batch, decoder, weight)
            del batch
            values = torch.cat([metrics, stats]).tolist()
            metrics_row = dict(zip(keys, values, strict=True))
            if curriculum:
                level = next_level
                k = env.easy_count
                easy_fraction = k/w.worlds
                metrics_row["easy_fraction"] = easy_fraction
                if k:
                    metrics_row["easy_success"] = env.success[:k].float().mean().item()
                if k < w.worlds:
                    metrics_row["workspace_success"] = env.success[k:].float().mean().item()
                metrics_row["curriculum_level"] = level
                rate = curriculum.observe(iteration, metrics_row["success"])
                if rate is not None:
                    metrics_row["rolling_success"] = rate
                promoted = iteration in (curriculum.easy_passed_at, curriculum.passed_at)
                if promoted:
                    ramp = "workspace starts" if env.easy_count else "reward and DR"
                    print(f"Ramping {ramp} after update {iteration} "
                          f"with {rate:.2%} training success", flush=True)
            now = perf_counter()-start
            steps += int(metrics_row["active_steps"]) if env.terminate else w.worlds*w.horizon
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now, lr=lr,
                       skipped_batches=skipped)
            row.update(metrics_row)
            record = json.dumps(row, allow_nan=False)
            print(record, file=log, flush=True)
            if iteration <= 3 or iteration % 10 == 0:
                print(record, flush=True)
            if now >= checkpoint or (curriculum and promoted):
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


if __name__ == "__main__":
    args = arguments()
    train(args.run, config(args.overrides))
