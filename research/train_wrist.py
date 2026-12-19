"""Time-limited asymmetric PPO from scratch or saved wrist weights. Run from repository root."""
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

from research.wrist import ANGLE_SCALE, Wrist, config
from research.wrist_recovery import reopening
from research.wrist_desk import add_props, enabled
from research.wrist_table import wrist_scene


def policy_rgb(rgb, mode):
    """Effective HWC policy input before the lossless channel packing."""
    if mode == "area2":
        return nn.functional.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return rgb


class Segmentation(nn.Module):
    """Train both RGB encoders to predict visible sponge and jaw coverage.

    The decoder is separate from Policy and never required by a rollout.
    """
    def __init__(self, net):
        super().__init__()
        channels = net.image[0].out_channels + net.correction.encoder[0].out_channels
        self.decoder = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 2, 1))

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


class Correction(nn.Module):
    """Learn a residual action from wrist RGB, joint feedback and the base action.

    The auxiliary branch predicts geometry from the shared features. Its
    labels never enter either actor and inference skips the prediction.
    """
    def __init__(self, size, state_dim, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*(size//4)**2, 128), nn.LayerNorm(128), nn.SiLU())
        self.control = nn.Sequential(nn.Linear(128+state_dim+6, 256), nn.SiLU(),
                                     nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 6))
        self.geometry = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)


class Policy(nn.Module):
    def __init__(self, w, state_dim, critic_dim):
        super().__init__()
        p = w.ppo
        self.mode = w.input_mode
        self.terminate = w.episode_ticks is not None
        if self.mode not in ("native", "area2", "detail2"):
            raise ValueError(f"Unknown wrist input mode {self.mode}")
        size = w.size if self.mode == "native" else w.size//2
        if size % 8 or (w.gru and not w.alignment):
            raise ValueError("Encoder size must be divisible by 8 and GRU requires alignment")
        channels = 12 if self.mode == "detail2" else 3
        length = w.horizon if w.episode_ticks is None else w.episode_ticks
        self.sequence = length if self.terminate or w.gru or self.mode != "native" else 1
        self.image = nn.Sequential(
            nn.Conv2d(channels, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*(size//8)**2, 64), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(64+state_dim, 128), nn.ELU(),
                                   nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 6), nn.Tanh())
        self.critic = nn.Sequential(nn.Linear(critic_dim, 256), nn.ELU(),
                                    nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.correction = Correction(size, state_dim, channels) if w.alignment else None
        self.scale = p.correction_scale if w.alignment else 0.
        self.gru = nn.GRU(64+128+state_dim, 128) if w.gru else None
        self.rho = p.noise_rho
        if not 0 <= self.rho < 1 or ((self.rho or p.adaptive_spread) and not w.gru):
            raise ValueError("Exploration requires a GRU and 0 <= noise_rho < 1")
        self.spread = None
        if w.gru:
            self.readout = nn.Linear(128, 6)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
        if p.adaptive_spread:
            if not 0 < p.spread_min < p.spread_max:
                raise ValueError("Expected 0 < spread_min < spread_max")
            self.bounds = math.log(p.spread_min), math.log(p.spread_max)
            # Keep paired runs' decoder initialization and RNG streams aligned.
            with torch.random.fork_rng(devices=[]):
                self.spread = nn.Sequential(nn.Linear(self.gru.input_size+self.gru.hidden_size, 64),
                                            nn.SiLU(), nn.Linear(64, 6))
            nn.init.zeros_(self.spread[-1].weight)
            nn.init.zeros_(self.spread[-1].bias)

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
        if self.gru is not None:
            current = torch.cat((visual, features, state), 1)
            inputs = current
            if positions is not None:
                # Only the GRU needs a rectangular time-major batch. Each
                # column has a valid prefix, so padding cannot affect it.
                index, total = positions
                inputs = inputs.new_zeros(total, inputs.size(1)).index_copy(0, index, inputs)
            seq, hidden = self.gru(inputs.view(steps, -1, inputs.size(1)), hidden)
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

    def initialize(self, weights):
        if self.spread is not None and "spread.0.weight" not in weights:
            for name, value in self.spread.state_dict().items():
                weights["spread."+name] = value
        if self.mode == "detail2" and weights["image.0.weight"].shape[1] == 3:
            for key in ("image.0.weight", "correction.encoder.0.weight"):
                if key in weights:
                    weights[key] = weights[key].repeat_interleave(4, dim=1)
        if self.gru is not None and "gru.weight_ih_l0" not in weights:
            weights.update({k: v for k, v in self.state_dict().items() if k.startswith(("gru.", "readout."))})
        if self.correction is not None and "correction.encoder.0.weight" not in weights:
            # Preserve the old value function exactly until PPO fits the new features.
            weights["critic.0.weight"] = nn.functional.pad(weights["critic.0.weight"], (0, 8))
            for name, value in self.correction.state_dict().items():
                weights["correction."+name] = value
        self.load_state_dict(weights)


def action_logp(mean, logstd, action, rho, worlds, positions=None):
    """Conditional log density of raw actions in time-major order, up to a constant.

    Reconstruct the preceding residual under the policy being scored. Prefix
    padding never precedes a live action within the same world.
    """
    z = (action-mean) / logstd.exp()
    normalizer = logstd.sum(-1)
    if rho:
        if positions is None:
            previous = nn.functional.pad(z[:-worlds], (0, 0, worlds, 0))
        else:
            live, total = positions
            full = z.new_zeros(total, z.size(1)).index_copy(0, live, z)
            previous = nn.functional.pad(full[:-worlds], (0, 0, worlds, 0))[live]
        # All worlds have a live initial action with unit innovation variance.
        z = torch.cat((z[:worlds], (z[worlds:]-rho*previous[worlds:])/math.sqrt(1-rho*rho)))
        normalizer = torch.cat((normalizer[:worlds], normalizer[worlds:]+z.size(1)*.5*math.log1p(-rho*rho)))
    return -0.5*z.square().sum(-1)-normalizer


def policy(env):
    state, critic = env.observe()
    w = env.w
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


def targets(rew, val, valid, p):
    """Zero the padded suffix before GAE, including the first post-hold value."""
    if valid is not None:
        rew = rew.masked_fill(~valid, 0)
        val = val.masked_fill(~valid, 0)
    advantages = torch.empty_like(val)
    gae = next_value = 0.
    for i in reversed(range(len(val))):
        delta = rew[i] + p.gamma*next_value - val[i]
        gae = delta + p.gamma*p.gae_lambda*gae
        advantages[i] = gae
        next_value = val[i]
    returns = val + advantages
    samples = advantages if valid is None else advantages[valid]
    advantages = (advantages-samples.mean())/(samples.std()+1e-8)
    return returns, advantages


@torch.no_grad()
def collect(env, net):
    env.reset()
    w, p = env.w, env.w.ppo
    images = torch.empty((env.limit, env.n, w.size, w.size, 3), device="cuda")
    data = []
    labels = []
    actor = Episode(net)
    noise = None
    for frame in images:
        frame.copy_(env.rgb)
        if env.desk and w.hiwonder.segmentation_weight:
            labels.append(env.desk.labels)
        state, critic = env.observe()
        mean, logstd = actor.distribution(frame, state)
        innovation = torch.randn_like(mean)
        if net.rho and noise is not None:
            noise = net.rho*noise + math.sqrt(1-net.rho**2)*innovation
        else:
            noise = innovation
        act = mean + noise*logstd.exp()
        val = net.critic(critic).squeeze(1)
        reward = env.step(act.masked_fill(env.success[:, None], 0) if env.terminate else act)
        data.append((state, critic, act, mean, logstd, val, reward, env.grasp,
                     env.xyz[:, 2].clone(), env.success))
    env.check()
    state, critic, act, mean, logstd, val, rew, grip, z, won = map(torch.stack, zip(*data))
    logp = action_logp(mean.flatten(0, 1), logstd.flatten(0, 1), act.flatten(0, 1),
                       net.rho, env.n).view_as(rew)
    valid = None
    if env.terminate:
        valid = torch.cat([torch.ones_like(won[:1]), ~won[:-1]])
        grip &= valid
        z.masked_fill_(~valid, 0)
        rew.masked_fill_(~valid, 0)
    returns, advantages = targets(rew, val, valid, p)
    metrics = torch.stack([rew.sum(0).mean(), grip.any(0).float().mean(),
                           ((z >= env.height) & grip).any(0).float().mean(),
                           won[-1].float().mean(), z.amax(0).mean()])
    batch = [x.flatten(0, 1) for x in (images, state, critic, act, logp, returns, advantages)]
    if labels:
        batch.append(torch.cat(labels))
    if env.terminate:
        batch.append(valid.flatten())
        metrics = torch.cat([metrics, torch.stack([valid.sum(), won[w.horizon-1].float().mean()])])
    return batch, metrics


def update(net, opt, batch, p, decoder=None, weight=0.):
    count = batch[0].size(0)
    steps = net.sequence
    if count % p.batch or p.batch % steps:
        raise ValueError("PPO batches must partition the rollout and contain complete sequences")
    offsets = torch.arange(steps, device="cuda")[:, None]*(count//steps)
    valid = batch[-1] if net.terminate else None
    stats = []
    for _ in range(p.epochs):
        worlds = torch.randperm(count//steps, device="cuda")
        for selected in worlds.split(p.batch//steps):
            index = (offsets+selected).flatten()
            positions = None
            if valid is not None:
                live = valid[index].nonzero().flatten()
                positions = live, index.numel()
                index = index[live]
            rgb, state, critic, act, old, target, adv = (x[index] for x in batch[:7])
            mean, features, _, _, logstd = net(rgb, state, steps=steps, positions=positions)
            logp = action_logp(mean, logstd, act, net.rho, len(selected), positions)
            ratio = (logp-old).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(1-p.clip, 1+p.clip)*adv)
            value_loss = (net.critic(critic).squeeze(1)-target).square().mean()
            # Fixed correlation adds a policy-independent constant to entropy.
            loss = -surrogate.mean()+p.value_weight*value_loss-p.entropy*logstd.sum(-1).mean()
            geometry_loss = loss.new_zeros(())
            if net.correction is not None:
                estimate = net.correction.geometry(features)
                geometry_loss = (estimate-critic[:, -8:]).square().mean()
                loss = loss + p.geometry_weight*geometry_loss
            segmentation_loss = loss.new_zeros(())
            if weight:
                segmentation_loss = decoder.loss(net, rgb, batch[7][index])
                loss = loss + weight*segmentation_loss
            with torch.no_grad():
                kl = (ratio-1-(logp-old)).mean()
                stats.append(torch.stack([loss, logstd.exp().mean(), kl, geometry_loss, segmentation_loss]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
            opt.step()
    return torch.stack(stats).mean(0)


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


def arguments(*, evaluation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory for this wrist run")
    parser.add_argument("--latency", choices=("true", "false"), help="override wrist timing simulation")
    if evaluation:
        parser.add_argument("--checkpoint", help="evaluate just one checkpoint in the run directory")
        parser.add_argument("--lift", choices=("policy", "recovery"),
                            help="run full lift episodes with or without empty-gripper recovery")
    else:
        parser.add_argument("--init", help="path to initial wrist weights")
        parser.add_argument("--dr", type=float, help="wrist observation randomization scale")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    if args.latency is not None:
        args.overrides.append("wrist.latency.enabled="+args.latency)
    if not evaluation:
        if args.init is not None:
            args.overrides.append("wrist.init_checkpoint="+json.dumps(args.init))
        if args.dr is not None:
            args.overrides.append(f"wrist.dr.scale={args.dr}")
    return args


def transfer_checker(cfg, env, net, decoder=None):
    """Fit the two visual encoders to the original policy on paired wrist images."""
    w = cfg.wrist
    if not w.checker.enabled or not w.init_checkpoint or not w.alignment:
        raise ValueError("Checker transfer needs a coarse-table alignment checkpoint and a checker")
    coarse = copy.deepcopy(cfg)
    if enabled(w):
        # The mounted 90 degree teacher sees the same pose and exposure.
        coarse.wrist.hiwonder.enabled = False
    else:
        coarse.wrist.checker.enabled = False
        coarse.wrist.mount.enabled = False
    scene = wrist_scene(coarse.wrist)
    if env.desk and env.desk.props:
        add_props(scene, visible=False)
    reference = Wrist(coarse, scene=scene)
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
    out.mkdir(parents=True, exist_ok=False)
    w = cfg.wrist
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.updates is not None and (type(w.updates) is not int or w.updates < 1):
        raise ValueError("wrist.updates must be a positive integer or null")
    if w.episode_ticks is not None and (type(w.episode_ticks) is not int or w.episode_ticks < w.horizon):
        raise ValueError("wrist.episode_ticks must cover the short horizon")
    if type(w.reopen_batches) is not int or w.reopen_batches < 0:
        raise ValueError("wrist.reopen_batches must be a nonnegative integer")
    if type(w.checker.transfer_batches) is not int or w.checker.transfer_batches < 0:
        raise ValueError("wrist.checker.transfer_batches must be a nonnegative integer")
    if enabled(w) and w.hiwonder.teacher is not None and not w.checker.transfer_batches:
        raise ValueError("Set wrist.checker.transfer_batches to use the mounted teacher")
    OmegaConf.save(w, out / 'config.yaml', resolve=True)
    setup(w.seed)
    env = Wrist(cfg)
    env.reset()
    net = policy(env)
    if env.desk and (not w.alignment or w.hiwonder.segmentation_weight < 0):
        raise ValueError("Desk training needs alignment and nonnegative mask weight")
    if w.init_checkpoint is not None:
        net.initialize(torch.load(w.init_checkpoint, weights_only=True))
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
    if w.gru:
        groups[0]["params"].extend([*net.gru.parameters(), *net.readout.parameters()])
    if net.spread is not None:
        groups[0]["params"].extend(net.spread.parameters())
    if w.reopen_batches:
        imitate_reopening(env, net)
    opt = torch.optim.Adam(groups, lr=w.ppo.lr, fused=True)
    torch.save(net.state_dict(), out/'initial.pt')
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"startup {start-START:.3f}s", flush=True)
    elapsed = 0.
    longest = 0.
    checkpoint = 60
    iteration = 0
    steps = 0
    keys = ['return', 'grasp', 'high', 'success', 'peak_z']
    if env.terminate:
        keys.extend(['active_steps', 'short'])
    keys.extend(['loss', 'std', 'kl', 'geometry_loss', 'segmentation_loss'])
    with (out / 'train.jsonl').open('w') as log:
        while True:
            if w.updates is None:
                if elapsed + longest >= w.seconds:
                    break
                progress = elapsed/w.seconds
            else:
                if iteration >= w.updates:
                    break
                progress = iteration/max(1, w.updates-1)
            iteration += 1
            batch, metrics = collect(env, net)
            lr = w.ppo.lr + (w.ppo.final_lr-w.ppo.lr)*progress
            opt.param_groups[0]["lr"] = lr
            if w.alignment:
                opt.param_groups[1]["lr"] = lr*w.ppo.base_lr_ratio
            stats = update(net, opt, batch, w.ppo, decoder, weight)
            del batch
            values = torch.cat([metrics, stats]).tolist()
            now = perf_counter()-start
            metrics_row = dict(zip(keys, values, strict=True))
            steps += int(metrics_row["active_steps"]) if env.terminate else w.worlds*w.horizon
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now, lr=lr)
            row.update(metrics_row)
            record = json.dumps(row, allow_nan=False)
            print(record, file=log, flush=True)
            if iteration <= 3 or iteration % 10 == 0:
                print(record, flush=True)
            if now >= checkpoint:
                torch.save(net.state_dict(), out/f"step{iteration}.pt")
                checkpoint += 60
            longest = max(longest, now-elapsed)
            elapsed = now
    torch.save(net.state_dict(), out/'final.pt')
    if weight:
        torch.save(decoder.state_dict(), out/'segmentation.pt')
    print(record, flush=True)


if __name__ == "__main__":
    args = arguments()
    train(args.run, config(args.overrides))
