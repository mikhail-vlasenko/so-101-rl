"""Wrist RGB, motor feedback and optional goals with private memory per episode."""
from itertools import islice
import math

import torch
from torch import nn

from src.policy.instruction import mask_channels
from src.policy.settings import rgb_size
from src.tasks import drawer, sponge_machine

VISUAL_FEATURES = 128


def policy_rgb(rgb, mode):
    """HWC policy input shared by collection, replay and diagnostics."""
    if mode == "area2":
        return nn.functional.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return rgb


def dense_layers(inputs, widths, activation, outputs):
    for width in widths:
        yield nn.Linear(inputs, width)
        yield activation()
        inputs = width
    yield nn.Linear(inputs, outputs)


class Encoder(nn.Sequential):
    """The second convolution supplies the training-only segmentation decoder."""
    def __init__(self, channels, size):
        super().__init__(
            nn.Conv2d(3, channels, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 2, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(channels*(size//4)**2, VISUAL_FEATURES),
            nn.LayerNorm(VISUAL_FEATURES), nn.SiLU())

    def spatial(self, rgb):
        x = (rgb.permute(0, 3, 1, 2)-.5)*2
        for layer in islice(self, 4):
            x = layer(x)
        return x

    def forward(self, rgb):
        spatial = x = self.spatial(rgb)
        for layer in islice(self, 4, None):
            x = layer(x)
        return x, spatial


class Policy(nn.Module):
    """One RGB encoder and a GRU receiving motor state and any goal every tick."""
    def __init__(self, w, state_dim, critic_dim):
        super().__init__()
        n, p = w.network, w.ppo
        if w.memory != "gru" or w.input_mode not in ("native", "area2"):
            raise ValueError("Use GRU memory and native or area2 wrist RGB")
        self.mode = w.input_mode
        self.rgb_size = rgb_size(w.size, self.mode)
        if self.rgb_size % 4 or min(n.channels, n.hidden, n.layers, *n.actor, *n.critic) < 1:
            raise ValueError("Use a multiple of four for RGB size and positive network dimensions")
        if (not 0 <= p.noise_rho < 1 or not 0 < p.spread_min < p.spread_max
                or p.geometry_weight < 0 or p.done_weight < 0
                or not 0 < p.done_threshold < 1 or p.done_streak < 1):
            raise ValueError("Invalid exploration or auxiliary supervision settings")
        self.drawer = drawer.enabled(w)
        self.machine = sponge_machine.enabled(w)
        self.sensors_only = self.drawer and w.drawer.sensors_only
        if self.sensors_only and w.hiwonder.segmentation_weight:
            raise ValueError("Sensor-only drawer PPO requires zero segmentation weight")
        if self.sensors_only:
            critic_dim = state_dim + n.hidden
        self.mask_channels = mask_channels(w.sort) if "sort" in w else drawer.mask_channels(w)
        self.sequence = w.horizon if w.episode_ticks is None else w.episode_ticks
        self.rho = p.noise_rho
        self.bounds = math.log(p.spread_min), math.log(p.spread_max)
        self.image = Encoder(n.channels, self.rgb_size)
        self.gru = nn.GRU(VISUAL_FEATURES+state_dim, n.hidden, n.layers)
        self.actor = nn.Sequential(*dense_layers(n.hidden, n.actor, nn.SiLU, 6), nn.Tanh())
        nn.init.orthogonal_(self.actor[-2].weight, gain=.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        # Consume the same initialization draws for paired exploration studies.
        spread = nn.Linear(n.hidden, 6)
        self.spread = spread if p.adaptive_spread else None
        if self.spread is not None:
            nn.init.zeros_(self.spread.weight)
            nn.init.zeros_(self.spread.bias)
        self.geometry = (
            nn.Sequential(nn.Linear(VISUAL_FEATURES, 128), nn.SiLU(), nn.Linear(128, 8))
            if not self.sensors_only and "sort" not in w and p.geometry_weight else None
        )
        self.done = nn.Linear(n.hidden, 1) if p.done_weight else None
        self.critic = nn.Sequential(*dense_layers(critic_dim, n.critic, nn.ELU, 1))

    def episode(self):
        return Episode(self)

    def prepare(self, rgb):
        """Convert raw frames to the HWC signal stored in the rollout."""
        return policy_rgb(rgb, self.mode)

    def forward(self, rgb, state, hidden=None, steps=1, *, positions=None):
        return self.forward_prepared(self.prepare(rgb), state, hidden, steps, positions=positions)[:5]

    def mean(self, rgb, state):
        return self(rgb, state)[0]

    def forward_prepared(self, rgb, state, hidden=None, steps=1, *, positions=None, decoder=None):
        visual, spatial = self.image(rgb)
        logits = decoder(spatial) if decoder is not None else None
        inputs = torch.cat((visual, state), 1)
        if positions is not None:
            index, total = positions
            inputs = inputs.new_zeros(total, inputs.size(1)).index_copy(0, index, inputs)
        sequence = inputs.view(steps, -1, inputs.size(1))
        outputs, hidden = self.gru(sequence, hidden)
        outputs = outputs.flatten(0, 1)
        if positions is not None:
            outputs = outputs[index]
        mean = self.actor(outputs)
        logstd = self.logstd.expand_as(mean)
        if self.spread is not None:
            logstd = logstd+self.spread(outputs)
        logstd = logstd.clamp(*self.bounds)
        return mean, outputs, visual, hidden, logstd, logits

    def initialize(self, weights, *, spread_multiplier=1., reset_spread=False):
        if not math.isfinite(spread_multiplier) or spread_multiplier <= 0:
            raise ValueError("Expected a finite, positive initial spread multiplier")
        weights = weights.copy()
        if reset_spread:
            if spread_multiplier != 1.:
                raise ValueError("Choose either imported spread scaling or a fresh spread")
            weights = {k: v for k, v in weights.items() if not k.startswith("spread.")}
            weights["logstd"] = self.logstd.detach().clone()
        if self.spread is not None and "spread.weight" not in weights:
            weights.update({"spread."+k: v for k, v in self.spread.state_dict().items()})
        if self.geometry is None:
            weights = {k: v for k, v in weights.items() if not k.startswith("geometry.")}
        elif "geometry.0.weight" not in weights:
            weights.update({"geometry."+k: v for k, v in self.geometry.state_dict().items()})
        if self.done is None:
            weights = {k: v for k, v in weights.items() if not k.startswith("done.")}
        elif "done.weight" not in weights:
            weights.update({"done."+k: v for k, v in self.done.state_dict().items()})
        fresh_critic = self.sensors_only and weights["critic.0.weight"].shape != self.critic[0].weight.shape
        if fresh_critic:
            # A privileged lift value function has no corresponding sensor inputs.
            weights.update({"critic."+k: v for k, v in self.critic.state_dict().items()})
        elif self.drawer or self.machine:
            # Transfer an ordinary lift critic without disturbing the final
            # eight privileged geometry inputs.
            first = weights["critic.0.weight"]
            extra = sponge_machine.EXTRA if self.machine else drawer.EXTRA
            if first.size(1)+extra == self.critic[0].in_features:
                weights["critic.0.weight"] = torch.cat(
                    [first[:, :-8], first.new_zeros(first.size(0), extra), first[:, -8:]], 1)
        self.load_state_dict(weights)
        if spread_multiplier != 1.:
            # Scale only imported exploration parameters. Loading trained weights
            # for evaluation uses load_state_dict directly and never scales again.
            with torch.no_grad():
                self.logstd.add_(math.log(spread_multiplier))
        return "scratch" if fresh_critic else "transfer"


def policy(env, *, settings=None):
    state, critic = env.observe()
    w = env.w if settings is None else settings
    return Policy(w, state.size(1), critic.size(1)).to(
        device=state.device, memory_format=torch.channels_last)


class Episode:
    """Keep recurrent state private to one rollout, including during recovery."""
    def __init__(self, net):
        self.net = net
        self.hidden = None
        self.done_prob = None

    def mean(self, rgb, state):
        return self.distribution(rgb, state)[0]

    def distribution(self, rgb, state):
        return self.distribution_prepared(self.net.prepare(rgb), state)

    def distribution_prepared(self, rgb, state):
        action, outputs, _, self.hidden, logstd, _ = self.net.forward_prepared(rgb, state, self.hidden)
        self.done_prob = None if self.net.done is None else self.net.done(outputs).squeeze(-1).sigmoid()
        return action, logstd
