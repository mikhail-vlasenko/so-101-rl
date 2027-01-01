"""Wrist RGB, motor feedback and optional goals with private memory per episode."""
from itertools import islice
import math

import torch
from torch import nn

from src.policy.instruction import mask_channels
from src.policy.settings import rgb_size
from src.tasks import drawer, sponge_machine

VISUAL_FEATURES = 128
ANGLE_SCALE = 4.
ERROR_SCALE = 10.


def motor_state(q, velocity, previous, target, origin):
    """Batched policy feedback, in training order and simulation time."""
    return torch.cat([(q-origin)*ANGLE_SCALE, velocity*0.25,
                      previous, (target.float()-q)*ERROR_SCALE], 1)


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
    def __init__(self, channels, size, *, flatten=True, features=VISUAL_FEATURES):
        layers = [
            nn.Conv2d(3, channels, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 2, 1), nn.SiLU(),
        ]
        if flatten:
            layers.extend([
                nn.Flatten(),
                nn.Linear(channels*(size//4)**2, features),
                nn.LayerNorm(features), nn.SiLU(),
            ])
        super().__init__(*layers)

    def spatial(self, rgb):
        x = (rgb.permute(0, 3, 1, 2)-.5)*2
        for layer in islice(self, 4):
            x = layer(x)
        return x

    def grid(self, rgb):
        spatial = x = self.spatial(rgb)
        for layer in islice(self, 4, 6):
            x = layer(x)
        return x, spatial

    def forward(self, rgb):
        spatial = x = self.spatial(rgb)
        for layer in islice(self, 4, None):
            x = layer(x)
        return x, spatial


class SpatialQueries(nn.Module):
    """Time-parallel goal-conditioned spatial attention over the 8x8 CNN grid.

    Conditions queries on (goal, motor) rather than the previous GRU state so
    the recurrent backbone keeps full fused cuDNN nn.GRU speed across rollouts.
    """
    def __init__(self, channels, grid_size, cond_dim, num_queries, *, features=VISUAL_FEATURES):
        super().__init__()
        self.channels = channels
        self.num_queries = num_queries
        self.scale = channels ** -0.5
        axis = torch.linspace(-1., 1., grid_size)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        coords = torch.stack((xx, yy), dim=-1).reshape(1, grid_size*grid_size, 2)
        self.register_buffer("coords", coords, persistent=False)
        self.query = nn.Linear(cond_dim, num_queries*channels)
        self.out = nn.Sequential(
            nn.Linear(num_queries*(channels+2), features),
            nn.LayerNorm(features), nn.SiLU())

    def forward(self, feat, cond):
        flat = feat.flatten(2).transpose(1, 2)
        q = self.query(cond).view(len(cond), self.num_queries, self.channels)
        weights = (q @ flat.transpose(1, 2) * self.scale).softmax(-1)
        values = torch.cat((flat, self.coords.expand(len(cond), -1, -1)), dim=-1)
        return self.out((weights @ values).flatten(1))


class Policy(nn.Module):
    """One RGB encoder and a GRU receiving motor state and any goal every tick."""
    def __init__(self, w, state_dim, critic_dim, *, goal_dim=0):
        super().__init__()
        n, p = w.network, w.ppo
        if w.memory != "gru" or w.input_mode not in ("native", "area2"):
            raise ValueError("Use GRU memory and native or area2 wrist RGB")
        self.mode = w.input_mode
        self.rgb_size = rgb_size(w.size, self.mode)
        visual_features = n.visual_features if "visual_features" in n else VISUAL_FEATURES
        if self.rgb_size % 4 or min(n.channels, visual_features, n.hidden, n.layers, *n.actor, *n.critic) < 1:
            raise ValueError("Use a multiple of four for RGB size and positive network dimensions")
        if (not 0 <= p.noise_rho < 1 or not 0 < p.spread_min < p.spread_max
                or p.geometry_weight < 0 or p.done_weight < 0
                or not 0 < p.done_threshold < 1 or p.done_streak < 1):
            raise ValueError("Invalid exploration or auxiliary supervision settings")
        goal_embed = n.goal_embed
        goal_vision = n.goal_vision
        goal_queries = n.goal_queries
        goal_skip = bool(n.goal_skip)
        if goal_dim < 0 or goal_dim >= state_dim or goal_embed < 0 or goal_queries < 1:
            raise ValueError("Invalid goal dimensions")
        if goal_vision not in ("none", "queries"):
            raise ValueError(f"Unknown goal_vision mode {goal_vision!r}")
        if not goal_dim and (goal_embed or goal_vision != "none" or goal_skip):
            raise ValueError("Goal conditioning requires a goal-conditioned task with goal_dim > 0")
        self.goal_dim = goal_dim
        self.motor_dim = state_dim - goal_dim
        self.z_dim = goal_embed if goal_embed else goal_dim
        self.goal_skip = goal_skip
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
        self.goal_proj = nn.Linear(goal_dim, goal_embed) if goal_embed else None
        self.image = Encoder(n.channels, self.rgb_size, flatten=goal_vision == "none", features=visual_features)
        self.queries = (
            SpatialQueries(n.channels, self.rgb_size//4, self.z_dim+self.motor_dim, goal_queries,
                           features=visual_features)
            if goal_vision == "queries" else None
        )
        gru_in = visual_features + self.motor_dim + self.z_dim
        self.gru = nn.GRU(gru_in, n.hidden, n.layers)
        head_dim = n.hidden + (self.z_dim if self.goal_skip else 0)
        self.actor = nn.Sequential(*dense_layers(head_dim, n.actor, nn.SiLU, 6), nn.Tanh())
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
            nn.Sequential(nn.Linear(visual_features, 128), nn.SiLU(), nn.Linear(128, 8))
            if not self.sensors_only and "sort" not in w and p.geometry_weight else None
        )
        self.done = nn.Linear(head_dim, 1) if p.done_weight else None
        self.critic = nn.Sequential(*dense_layers(critic_dim, n.critic, nn.ELU, 1))

    def _goal_vector(self, state):
        if not self.goal_dim:
            return None
        raw = state[:, -self.goal_dim:]
        if self.goal_proj is None:
            return raw
        return nn.functional.normalize(self.goal_proj(raw), dim=-1) * 3.0

    def done_logit(self, outputs, state):
        if self.goal_skip:
            outputs = torch.cat((outputs, self._goal_vector(state)), 1)
        return self.done(outputs).squeeze(-1)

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
        z = self._goal_vector(state)
        if self.queries is not None:
            feat, spatial = self.image.grid(rgb)
            motor = state[:, :self.motor_dim]
            visual = self.queries(feat, torch.cat((z, motor), 1))
            inputs = torch.cat((visual, motor, z), 1)
        else:
            visual, spatial = self.image(rgb)
            if self.goal_proj is not None:
                inputs = torch.cat((visual, state[:, :self.motor_dim], z), 1)
            else:
                inputs = torch.cat((visual, state), 1)
        logits = decoder(spatial) if decoder is not None else None
        if positions is not None:
            index, total = positions
            inputs = inputs.new_zeros(total, inputs.size(1)).index_copy(0, index, inputs)
        sequence = inputs.view(steps, -1, inputs.size(1))
        outputs, hidden = self.gru(sequence, hidden)
        outputs = outputs.flatten(0, 1)
        if positions is not None:
            outputs = outputs[index]
        head_in = torch.cat((outputs, z), 1) if self.goal_skip else outputs
        mean = self.actor(head_in)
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
        first = weights["critic.0.weight"]
        expected = self.critic[0].weight.shape
        if (self.drawer or self.machine) and not self.sensors_only:
            # Transfer an ordinary lift critic without disturbing the final
            # eight privileged geometry inputs.
            extra = sponge_machine.EXTRA if self.machine else drawer.EXTRA
            if first.size(0) == expected[0] and first.size(1)+extra == expected[1]:
                weights["critic.0.weight"] = torch.cat(
                    [first[:, :-8], first.new_zeros(first.size(0), extra), first[:, -8:]], 1)
                first = weights["critic.0.weight"]
        fresh_critic = first.shape[0] == expected[0] and first.shape[1] != expected[1]
        if fresh_critic:
            # Reinitialize only the critic when privileged input width changes
            # (e.g. sensor-only transfer or multi-object critic expansion).
            weights.update({"critic."+k: v for k, v in self.critic.state_dict().items()})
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
    goal_dim = env.sort.command.size(1) if env.sort else 0
    return Policy(w, state.size(1), critic.size(1), goal_dim=goal_dim).to(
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
        self.done_prob = None if self.net.done is None else self.net.done_logit(outputs, state).sigmoid()
        return action, logstd
