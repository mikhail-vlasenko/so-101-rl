"""Time-limited asymmetric PPO from scratch or saved wrist weights. Run from repository root."""
from time import perf_counter

START = perf_counter()

import copy
import json
from pathlib import Path
import argparse

from omegaconf import OmegaConf
import torch
from torch import nn

from research.wrist import Wrist, config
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
        if self.mode not in ("native", "area2", "detail2"):
            raise ValueError(f"Unknown wrist input mode {self.mode}")
        size = w.size if self.mode == "native" else w.size//2
        if size % 8 or (w.gru and not w.alignment):
            raise ValueError("Encoder size must be divisible by 8 and GRU requires alignment")
        channels = 12 if self.mode == "detail2" else 3
        self.sequence = w.horizon if w.gru or self.mode != "native" else 1
        network = w.network
        if network.channels < 2 or network.channels % 2 or network.extra_convs < 0:
            raise ValueError("Use a positive even channel count and nonnegative extra_convs")
        if min(network.hidden, network.layers, *network.actor, *network.control, *network.critic) < 1:
            raise ValueError("Network widths and GRU layer count must be positive")
        c = network.channels
        self.image = nn.Sequential(
            nn.Conv2d(channels, c//2, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(c//2, c, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(),
            *extra_convs(c, network.extra_convs),
            nn.Flatten(), nn.Linear(c*(size//8)**2, 64), nn.Tanh())
        self.actor = nn.Sequential(*dense_layers(64+state_dim, network.actor, nn.ELU, 6), nn.Tanh())
        self.critic = nn.Sequential(*dense_layers(critic_dim, network.critic, nn.ELU, 1))
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.correction = Correction(size, state_dim, channels, network) if w.alignment else None
        self.scale = p.correction_scale if w.alignment else 0.
        self.gru = nn.GRU(64+128+state_dim, network.hidden, network.layers) if w.gru else None
        if w.gru:
            self.readout = nn.Linear(network.hidden, 6)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)

    def pixels(self, rgb):
        x = policy_rgb(rgb, self.mode).permute(0, 3, 1, 2)
        x = (x-.5)*2
        if self.mode == "detail2":
            # Replicated kernels then compute the original 2x2 average at init.
            x = nn.functional.pixel_unshuffle(x, 2)*.25
        return x

    def predict(self, rgb, state):
        return self.forward(rgb, state)[:3]

    def forward(self, rgb, state, hidden=None, steps=1):
        pixels = self.pixels(rgb)
        visual = self.image(pixels)
        base = self.actor(torch.cat([visual, state], 1))
        if self.correction is None:
            return base, None, visual, None
        features = self.correction.encoder(pixels)
        delta = self.correction.control(torch.cat([features, state, base], 1))
        if self.gru is not None:
            inputs = torch.cat((visual, features, state), 1)
            seq, hidden = self.gru(inputs.view(steps, -1, inputs.size(1)), hidden)
            delta = delta + self.readout(seq.flatten(0, 1))
        return (base+self.scale*delta).clamp(-1, 1), features, visual, hidden

    def mean(self, rgb, state):
        return self.predict(rgb, state)[0]

    def initialize(self, weights):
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

    def logp(self, mean, action):
        z = (action-mean) / self.logstd.exp()
        return -0.5*z.square().sum(-1)-self.logstd.sum()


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
        action, _, _, self.hidden = self.net(rgb, state, self.hidden)
        return action


@torch.no_grad()
def collect(env, net):
    env.reset()
    w, p = env.w, env.w.ppo
    images = torch.empty((w.horizon, env.n, w.size, w.size, 3), device="cuda")
    data = []
    labels = []
    actor = Episode(net)
    for frame in images:
        frame.copy_(env.rgb)
        if env.desk and w.hiwonder.segmentation_weight:
            labels.append(env.desk.labels)
        state, critic = env.observe()
        mean = actor.mean(frame, state)
        act = mean + torch.randn_like(mean)*net.logstd.exp()
        logp = net.logp(mean, act)
        val = net.critic(critic).squeeze(1)
        reward = env.step(act)
        data.append((state, critic, act, logp, val, reward, env.grasp,
                     env.xyz[:, 2].clone(), env.success))
    env.check()
    state, critic, act, logp, val, rew, grip, z, won = map(torch.stack, zip(*data))
    # Every rollout ends at a true episode boundary.
    advantages = torch.empty_like(val)
    gae = next_value = 0.
    for i in reversed(range(w.horizon)):
        delta = rew[i] + p.gamma*next_value - val[i]
        gae = delta + p.gamma*p.gae_lambda*gae
        advantages[i] = gae
        next_value = val[i]
    returns = val + advantages
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    metrics = torch.stack([rew.sum(0).mean(), grip.any(0).float().mean(),
                           ((z >= env.height) & grip).any(0).float().mean(),
                           won[-1].float().mean(), z.amax(0).mean()])
    batch = [x.flatten(0, 1) for x in (images, state, critic, act, logp, returns, advantages)]
    if labels:
        batch.append(torch.cat(labels))
    return batch, metrics


def update(net, opt, batch, p, decoder=None, weight=0.):
    count = batch[0].size(0)
    steps = net.sequence
    if count % p.batch or p.batch % steps:
        raise ValueError("PPO batches must partition the rollout and contain complete sequences")
    offsets = torch.arange(steps, device="cuda")[:, None]*(count//steps)
    stats = []
    for _ in range(p.epochs):
        worlds = torch.randperm(count//steps, device="cuda")
        for selected in worlds.split(p.batch//steps):
            index = (offsets+selected).flatten()
            rgb, state, critic, act, old, target, adv = (x[index] for x in batch[:7])
            mean, features, _, _ = net(rgb, state, steps=steps)
            logp = net.logp(mean, act)
            ratio = (logp-old).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(1-p.clip, 1+p.clip)*adv)
            value_loss = (net.critic(critic).squeeze(1)-target).square().mean()
            loss = -surrogate.mean()+p.value_weight*value_loss-p.entropy*net.logstd.sum()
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
                stats.append(torch.stack([loss, net.logstd.exp().mean(), kl, geometry_loss, segmentation_loss]))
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


def train(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    w = cfg.wrist
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.updates is not None and (type(w.updates) is not int or w.updates < 1):
        raise ValueError("wrist.updates must be a positive integer or null")
    if type(w.checker.transfer_batches) is not int or w.checker.transfer_batches < 0:
        raise ValueError("wrist.checker.transfer_batches must be a nonnegative integer")
    if enabled(w) and w.hiwonder.teacher is not None and not w.checker.transfer_batches:
        raise ValueError("Set wrist.checker.transfer_batches to use the mounted teacher")
    OmegaConf.save(w, out / 'config.yaml', resolve=True)
    setup(w.seed)
    env = Wrist(cfg)
    env.reset()
    net = policy(env)
    print("policy_parameters", sum(p.numel() for p in net.parameters()))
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
    opt = torch.optim.Adam(groups, lr=w.ppo.lr, fused=True)
    torch.save(net.state_dict(), out/'initial.pt')
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"startup {start-START:.3f}s", flush=True)
    elapsed = 0.
    longest = 0.
    checkpoint = 60
    iteration = 0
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
            steps = w.worlds*w.horizon*iteration
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now, lr=lr)
            row.update(zip(['return', 'grasp', 'high', 'success', 'peak_z', 'loss', 'std',
                            'kl', 'geometry_loss', 'segmentation_loss'], values, strict=True))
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
