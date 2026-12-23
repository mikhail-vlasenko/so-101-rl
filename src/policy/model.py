"""Wrist RGB, motor feedback and optional goals with private memory per episode."""
from itertools import islice
import math

import torch
from torch import nn

from src.policy.instruction import SUBJECTS, mask_channels, subject_bits, uses_pair
from src.policy.settings import rgb_size
from src.policy.temporal import TemporalTransformer
from src.tasks import drawer, sponge_machine

VISUAL_FEATURES = 64
MOTOR_INPUTS = 24


def policy_rgb(rgb, mode):
    """Effective HWC policy input before the lossless channel packing."""
    if mode == "area2":
        return nn.functional.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return rgb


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
    def __init__(self, size, state_dim, channels, network, paired):
        super().__init__()
        c = network.channels
        self.encoder = Encoder(
            [nn.Conv2d(channels, c, 3, 2, 1), nn.SiLU(),
             nn.Conv2d(c, c, 3, 1, 1), nn.SiLU()],
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(),
            *extra_convs(c, network.extra_convs),
            nn.Flatten(), nn.Linear(c*(size//4)**2, 128), nn.LayerNorm(128), nn.SiLU())
        self.control = nn.Sequential(*dense_layers(128+state_dim+6, network.control, nn.SiLU, 6))
        self.paired = paired
        inputs = 128 + (len(SUBJECTS) if paired else 0)
        self.geometry = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 8))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def predict_geometry(self, features, state):
        # A single scene has two possible alignment labels. Select which
        # one to predict only after the shared image-only encoder.
        if self.paired:
            features = torch.cat((features, subject_bits(state)), 1)
        return self.geometry(features)


class WristPolicy(nn.Module):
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


class RecurrentPolicy(WristPolicy):
    """Initialize every GRU layer from the instruction once per episode."""
    correction = None
    sensors_only = False

    def __init__(self, w, state_dim, critic_dim):
        super().__init__()
        n, p = w.network, w.ppo
        self.mode = w.input_mode
        self.rgb_size = rgb_size(w.size, self.mode)
        if (not uses_pair(w) or w.memory != "gru" or w.alignment or w.sort.object_readout
                or w.init_checkpoint or p.geometry_weight or n.extra_convs or not p.adaptive_spread
                or self.mode != "area2" or self.rgb_size != 32 or w.hiwonder.segmentation_weight < 0):
            raise ValueError("Use the recurrent Workbench recipe with 32 px RGB and scratch initialization")
        self.mask_channels = mask_channels(w.sort.study)
        self.sequence = w.episode_ticks
        self.rho = p.noise_rho
        self.bounds = math.log(p.spread_min), math.log(p.spread_max)
        c, h = n.channels, n.hidden
        self.image = Encoder(
            [nn.Conv2d(3, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1), nn.SiLU()],
            nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(c*8*8, 128), nn.LayerNorm(128), nn.SiLU())
        self.goal = nn.Linear(state_dim-MOTOR_INPUTS, n.layers*h)
        self.gru = nn.GRU(128+MOTOR_INPUTS, h, n.layers)
        # Give the initial command a long-lived path through the update gates.
        for _, _, bias, _ in self.gru.all_weights:
            nn.init.constant_(bias[h:2*h], 3.)
        self.actor = nn.Sequential(*dense_layers(h, n.actor, nn.SiLU, 6), nn.Tanh())
        nn.init.orthogonal_(self.actor[-2].weight, gain=.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        self.spread = nn.Linear(h, 6)
        nn.init.zeros_(self.spread.weight)
        nn.init.zeros_(self.spread.bias)
        self.critic = nn.Sequential(*dense_layers(critic_dim, n.critic, nn.ELU, 1))

    def forward_prepared(self, rgb, state, hidden=None, steps=1, *, positions=None, decoder=None):
        visual, spatial = self.image(self.pixels(rgb))
        logits = decoder.decode(spatial) if decoder is not None else None
        inputs = torch.cat((visual, state[:, :MOTOR_INPUTS]), 1)
        if positions is not None:
            index, total = positions
            inputs = inputs.new_zeros(total, inputs.size(1)).index_copy(0, index, inputs)
        sequence = inputs.view(steps, -1, inputs.size(1))
        if hidden is None:
            # PPO keeps complete time-major episodes. Every first tick is live.
            goal = self.goal(state[:sequence.size(1), MOTOR_INPUTS:]).tanh()
            hidden = goal.view(len(goal), self.gru.num_layers, -1).transpose(0, 1).contiguous()
        outputs, hidden = self.gru(sequence, hidden)
        outputs = outputs.flatten(0, 1)
        if positions is not None:
            outputs = outputs[index]
        logstd = (self.logstd+self.spread(outputs)).clamp(*self.bounds)
        return self.actor(outputs), None, visual, hidden, logstd, outputs, logits


class Policy(WristPolicy):
    def __init__(self, w, state_dim, critic_dim):
        super().__init__()
        p = w.ppo
        self.mode = w.input_mode
        self.rgb_size = rgb_size(w.size, self.mode)
        self.drawer = drawer.enabled(w)
        self.mask_channels = drawer.mask_channels(w)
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
            nn.Flatten(), nn.Linear(c*(size//8)**2, VISUAL_FEATURES), nn.Tanh())
        self.actor = nn.Sequential(*dense_layers(VISUAL_FEATURES+state_dim, network.actor, nn.ELU, 6), nn.Tanh())
        if self.sensors_only:
            if w.memory != "gru" or p.geometry_weight or w.hiwonder.segmentation_weight:
                raise ValueError("Sensor-only drawer PPO needs a GRU and zero auxiliary weights")
            critic_dim = state_dim + network.hidden
        self.critic = nn.Sequential(*dense_layers(critic_dim, network.critic, nn.ELU, 1))
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)
        separate = uses_pair(w) and "object_readout" in w.sort and w.sort.object_readout
        if separate and not w.alignment:
            raise ValueError("Object readout needs the alignment encoder")
        self.correction = Correction(size, state_dim, channels, network, uses_pair(w) and not separate) if w.alignment else None
        self.scale = p.correction_scale if w.alignment else 0.
        self.rho = p.noise_rho
        if not 0 <= self.rho < 1 or ((self.rho or p.adaptive_spread) and not temporal):
            raise ValueError("Exploration requires memory and 0 <= noise_rho < 1")
        self.spread = None
        inputs = VISUAL_FEATURES+128+state_dim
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
        # All object descriptions are computed from the same image. Only
        # the policy selects one, then shares motor control across subjects.
        self.objects = nn.Linear(128, len(SUBJECTS)*128) if separate else None

    @property
    def memory(self):
        return self.transformer if self.transformer is not None else self.gru

    def forward_prepared(self, rgb, state, hidden=None, steps=1, *, positions=None, decoder=None):
        """Score stored frames once, optionally decoding masks from both shared maps."""
        pixels = self.pixels(rgb)
        visual, first = self.image(pixels)
        if self.objects is not None:
            selection = subject_bits(state)
            state = state.clone()
            subject_bits(state).zero_()
        base = self.actor(torch.cat([visual, state], 1))
        logstd = self.logstd.expand_as(base)
        if self.correction is None:
            return base, None, visual, None, logstd, None, None
        features, second = self.correction.encoder(pixels)
        if self.objects is not None:
            descriptions = self.objects(features).view(len(features), len(SUBJECTS), -1)
            features = (descriptions * selection.unsqueeze(-1)).sum(1)
        logits = decoder.decode(first, second) if decoder is not None else None
        delta = self.correction.control(torch.cat([features, state, base], 1))
        outputs = None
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
        return (base+self.scale*delta).clamp(-1, 1), features, visual, hidden, logstd, outputs, logits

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
        fresh_critic = self.sensors_only and weights["critic.0.weight"].shape != self.critic[0].weight.shape
        if fresh_critic:
            # A privileged lift value function has no corresponding sensor inputs.
            weights.update({"critic."+k: v for k, v in self.critic.state_dict().items()})
        elif self.drawer or self.machine:
            # Transfer an ordinary lift critic without disturbing the final
            # eight geometry inputs, also used as supervision by PPO.
            first = weights["critic.0.weight"]
            extra = sponge_machine.EXTRA if self.machine else drawer.EXTRA
            if first.size(1)+extra == self.critic[0].in_features:
                weights["critic.0.weight"] = torch.cat(
                    [first[:, :-8], first.new_zeros(first.size(0), extra), first[:, -8:]], 1)
        if self.correction is not None and self.correction.paired:
            key = "correction.geometry.0.weight"
            weight = weights[key]
            if weight.size(1)+len(SUBJECTS) == self.correction.geometry[0].in_features:
                weights[key] = torch.nn.functional.pad(weight, (0, len(SUBJECTS)))
        self.load_state_dict(weights)
        if spread_multiplier != 1.:
            # Scale only imported exploration parameters. Loading trained weights
            # for evaluation uses load_state_dict directly and never scales again.
            with torch.no_grad():
                self.logstd.add_(math.log(spread_multiplier))
        return "scratch" if fresh_critic else "transfer"


def build_policy(w, state_dim, critic_dim):
    if "single_cnn" in w.network and w.network.single_cnn:
        return RecurrentPolicy(w, state_dim, critic_dim)
    return Policy(w, state_dim, critic_dim)


def policy(env, *, settings=None):
    state, critic = env.observe()
    w = env.w if settings is None else settings
    return build_policy(w, state.size(1), critic.size(1)).to(
        device=state.device, memory_format=torch.channels_last)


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
        action, _, _, self.hidden, logstd, _, _ = self.net.forward_prepared(rgb, state, self.hidden)
        return action, logstd
