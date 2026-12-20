"""Budgeted asymmetric TorchRL PPO from scratch or saved weights.

Run from the repository root. Import the learner only for training so that
evaluation and rollout scripts can load plain PyTorch weights.
"""
from time import perf_counter

START = perf_counter()

import copy
import json
import math
from itertools import islice
from pathlib import Path
import argparse

from omegaconf import OmegaConf
import torch
from torch import nn

from src.tasks import drawer, sponge_machine
from src.sim.env import ConstraintOverflow, LiftEnv, config
from src.policy.checkpoint import rgb_size
from src.policy.temporal import TemporalTransformer
from real.twin.constants import DRIVE_SESSION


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
        channels = net.image.spatial_channels + net.correction.encoder.spatial_channels
        self.decoder = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 2, 1))

    def forward(self, net, rgb):
        """Standalone masks for raw camera frames at evaluation time."""
        pixels = net.pixels(net.prepare(rgb))
        return self.decode(net.image.spatial(pixels), net.correction.encoder.spatial(pixels))

    def decode(self, first, second):
        return self.decoder(torch.cat((first, second), 1))

    @staticmethod
    def loss(logits, labels):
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


class Encoder(nn.Sequential):
    """Expose the mask-resolution activations while retaining flat checkpoint keys."""
    def __init__(self, stem, *tail):
        super().__init__(*stem, *tail)
        self.split = len(stem)
        self.spatial_channels = next(
            layer.out_channels for layer in reversed(stem) if isinstance(layer, nn.Conv2d))

    def spatial(self, x):
        for layer in islice(self, self.split):
            x = layer(x)
        return x

    def forward(self, x):
        spatial = x = self.spatial(x)
        for layer in islice(self, self.split, None):
            x = layer(x)
        return x, spatial


class Correction(nn.Module):
    """Learn a residual action from wrist RGB, joint feedback and the base action.

    The auxiliary branch predicts geometry from the shared features. Its
    labels never enter either actor and inference skips the prediction.
    """
    def __init__(self, size, state_dim, channels, network):
        super().__init__()
        c = network.channels
        self.encoder = Encoder(
            [nn.Conv2d(channels, c, 3, 2, 1), nn.SiLU(),
             nn.Conv2d(c, c, 3, 1, 1), nn.SiLU()],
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
        self.rgb_size = rgb_size(w.size, self.mode)
        self.drawer = drawer.enabled(w)
        self.machine = sponge_machine.enabled(w)
        self.sensors_only = self.drawer and "sensors_only" in w.drawer and w.drawer.sensors_only
        self.terminate = w.episode_ticks is not None
        if self.mode not in ("native", "area2", "detail2"):
            raise ValueError(f"Unknown input mode {self.mode}")
        size = w.size if self.mode == "native" else w.size//2
        if w.memory not in ("gru", "transformer", "feedforward"):
            raise ValueError("Choose lift.memory=gru, transformer or feedforward")
        temporal = w.memory != "feedforward"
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
        self.image = Encoder(
            [nn.Conv2d(channels, c//2, 5, 2, 2), nn.SiLU()],
            nn.Conv2d(c//2, c, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(),
            *extra_convs(c, network.extra_convs),
            nn.Flatten(), nn.Linear(c*(size//8)**2, 64), nn.Tanh())
        self.actor = nn.Sequential(*dense_layers(64+state_dim, network.actor, nn.ELU, 6), nn.Tanh())
        if self.sensors_only:
            if w.memory != "gru" or p.geometry_weight or w.hiwonder.segmentation_weight:
                raise ValueError("Sensor-only drawer PPO needs a GRU and zero auxiliary weights")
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
        self.gru = nn.GRU(inputs, network.hidden, network.layers) if w.memory == "gru" else None
        self.transformer = TemporalTransformer(inputs, network, length) if w.memory == "transformer" else None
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

    def prepare(self, rgb):
        """Convert raw frames to the HWC signal stored in the rollout."""
        return policy_rgb(rgb, self.mode)

    def pixels(self, prepared):
        x = prepared.permute(0, 3, 1, 2)
        x = (x-.5)*2
        if self.mode == "detail2":
            # Replicated kernels then compute the original 2x2 average at init.
            x = nn.functional.pixel_unshuffle(x, 2)*.25
        return x

    def forward(self, rgb, state, hidden=None, steps=1, *, positions=None):
        return self.forward_prepared(self.prepare(rgb), state, hidden, steps, positions=positions)[:5]

    def forward_prepared(self, rgb, state, hidden=None, steps=1, *, positions=None, decoder=None):
        """Score stored frames once, optionally decoding masks from both shared maps."""
        pixels = self.pixels(rgb)
        visual, first = self.image(pixels)
        base = self.actor(torch.cat([visual, state], 1))
        logstd = self.logstd.expand_as(base)
        if self.correction is None:
            return base, None, visual, None, logstd, None
        features, second = self.correction.encoder(pixels)
        logits = decoder.decode(first, second) if decoder is not None else None
        delta = self.correction.control(torch.cat([features, state, base], 1))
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
        return (base+self.scale*delta).clamp(-1, 1), features, visual, hidden, logstd, logits

    def mean(self, rgb, state):
        return self(rgb, state)[0]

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
        if self.sensors_only and weights["critic.0.weight"].shape != self.critic[0].weight.shape:
            # A privileged lift value function has no corresponding sensor inputs.
            weights.update({"critic."+k: v for k, v in self.critic.state_dict().items()})
        elif self.drawer or self.machine:
            # Transfer an ordinary lift critic without disturbing the final
            # eight geometry inputs, also used as supervision by PPO.
            first = weights["critic.0.weight"]
            extra = sponge_machine.EXTRA if self.machine else 3
            if first.size(1)+extra == self.critic[0].in_features:
                weights["critic.0.weight"] = torch.cat(
                    [first[:, :-8], first.new_zeros(first.size(0), extra), first[:, -8:]], 1)
        self.load_state_dict(weights)
        if spread_multiplier != 1.:
            # Scale only imported exploration parameters. Loading trained weights
            # for evaluation uses load_state_dict directly and never scales again.
            with torch.no_grad():
                self.logstd.add_(math.log(spread_multiplier))


def policy(env, *, settings=None):
    state, critic = env.observe()
    w = env.w if settings is None else settings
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
        return self.distribution_prepared(self.net.prepare(rgb), state)

    def distribution_prepared(self, rgb, state):
        action, _, _, self.hidden, logstd, _ = self.net.forward_prepared(rgb, state, self.hidden)
        return action, logstd


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


def arguments(*, evaluation=False):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, help="directory for this run")
    if evaluation:
        parser.add_argument("--nominal", action="store_true",
                            help="evaluate the nominal workspace before the randomization ramp")
        parser.add_argument("--checkpoint", help="evaluate just one checkpoint in the run directory")
        parser.add_argument("--lift", choices=("policy", "recovery"),
                            help="run full lift episodes with or without empty-gripper recovery")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as lift.latency.enabled=false")
    return parser.parse_args()


def save_config(out, w):
    settings = OmegaConf.to_container(w, resolve=True)
    settings["drive_session"] = DRIVE_SESSION
    OmegaConf.save(settings, out / "config.yaml")


def train(out, cfg):
    from src.training.curriculum import Curriculum, apply_level, progress, validate
    from src.training.ppo import PPO

    w = cfg.lift
    validate(w)
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.episode_ticks is not None and (type(w.episode_ticks) is not int or w.episode_ticks < w.horizon):
        raise ValueError("lift.episode_ticks must cover the short horizon")
    out.mkdir(parents=True, exist_ok=False)
    save_config(out, w)
    setup(w.seed)
    env = LiftEnv(copy.deepcopy(cfg) if w.curriculum.enabled else cfg)
    if w.curriculum.enabled:
        apply_level(env, w, 0.)
    env.reset()
    net = policy(env)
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
    if w.init_decoder is not None:
        if not weight:
            raise ValueError("Loading a mask decoder requires segmentation supervision")
        decoder.load_state_dict(torch.load(w.init_decoder, weights_only=True))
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
            curiosity = VisualCuriosity(w.drawer.curiosity, net.logstd.device, w.seed)
        elif net.sensors_only:
            raise ValueError("Sensor-only PPO excludes simulator-based bonuses")
        else:
            curiosity = Curiosity(w.drawer.curiosity, net.logstd.device, w.seed)
    learner = PPO(net, w.ppo, curiosity)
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
            stats = learner.update(opt, batch, decoder, weight)
            del batch
            metrics.update(stats)
            values = torch.stack(tuple(metrics.values())).tolist()
            metrics_row = dict(zip(metrics, values, strict=True))
            promoted = False
            if env.machine:
                task = env.machine
                metrics_row.update(task.metrics())
                rate = env.success[~task.rehearsal].float().mean().item()
                metrics_row["stage_success"] = rate
                promoted = task.schedule.observe(rate)
                if promoted:
                    print(f"Machine advancing to {task.schedule.stage}, delay {task.schedule.ticks}", flush=True)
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


if __name__ == "__main__":
    args = arguments()
    train(args.run, config(args.overrides))
