"""Single continuous velocity policy. All readouts share one motor head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .commands import BITS, PROMPTS
from .desk import HORIZON
from .phrases import frozen
from .pixels import SpatialCNN
from .sensors import MOTOR, SLOTS


@dataclass(frozen=True)
class Recipe:
    """The width-grip experiment also uses centered holds, coarsened feedback
    and mixed-phase rehearsal. Fixed contact retains the historical controls.
    """

    view: str = "exact"
    fusion: str = "dual"
    language: str = "bits"
    memory: str = "gru"
    color: bool = False
    omit: int = -1
    disturb: bool = False
    auxiliary: bool = False
    overview: str = "none"
    segment: bool = False
    footprint: bool = False
    lens: bool = False
    mastery: bool = False
    timing: bool = False
    width_grip: bool = False


def bank(recipe: Recipe) -> Tensor:
    if recipe.language == "bits":
        return torch.tensor(BITS)[:, None].expand(-1, PROMPTS.shape[1], -1)
    if recipe.language in ("minilm", "bge"):
        return torch.from_numpy(frozen("command", recipe.language))
    raise ValueError(recipe.language)


class History(nn.Module):
    """One pre-normalized causal transformer block with streaming key/value cache."""

    def __init__(self):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, HORIZON, 64) * 0.02)
        self.qkv = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 192))
        self.project = nn.Linear(64, 64)
        self.mlp = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64)
        )

    def forward(self, x: Tensor, cache: Tensor | None) -> tuple[Tensor, Tensor]:
        offset = 0 if cache is None else cache.size(3)
        if offset and x.shape[1] != 1:
            raise ValueError("Streaming takes one frame at a time")
        x = x + self.position[:, offset : offset + x.shape[1]]
        q, k, v = self.qkv(x).view(*x.shape[:2], 3, 4, 16).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k = torch.cat((cache[0], k), 2)
            v = torch.cat((cache[1], v), 2)
        context = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=x.shape[1] > 1)
        state = x + self.project(context.transpose(1, 2).reshape_as(x))
        return state + self.mlp(state), torch.stack((k, v))


class Actor(nn.Module):
    def __init__(self, recipe: Recipe, dim: int):
        super().__init__()
        if recipe.auxiliary and recipe.memory in ("none", "stack"):
            raise ValueError("State prediction needs a trainable history representation")
        if recipe.segment and recipe.view != "pixels":
            raise ValueError("Segmentation needs the joint pixel encoder")
        self.shared_maps = recipe.view == "pixels" and not recipe.color
        if self.shared_maps and recipe.fusion not in ("late", "roles"):
            raise ValueError("Neutral RGB uses all learned maps without fixed role assignments")
        self.recipe = recipe
        # Preserve the same initialization order across readouts. Exact roles
        # bypass the language layers, so these weights receive no gradient.
        self.language = nn.Sequential(nn.Linear(dim, 32), nn.LayerNorm(32), nn.SiLU())
        self.read = nn.Linear(32, 4)
        text_width = 32
        if recipe.fusion == "late":
            width = SLOTS * 3
        elif recipe.fusion == "film":
            width = SLOTS * 3
            self.affine = nn.Linear(32, 2 * width)
        elif recipe.fusion == "attention":
            width = 3
            self.query = nn.Linear(32 + MOTOR, 32)
            self.keys = nn.Linear(3, 32)
            self.slot = nn.Parameter(torch.randn(4, 32) * 0.15)
        elif recipe.fusion == "object":
            width = 9
        elif recipe.fusion == "dual":
            width = 6
        elif recipe.fusion == "roles":
            width = 6
            text_width = 3
            if self.shared_maps:
                # Both queries attend to all learned maps. Pass identity and
                # side through too, for shape-specific grasp and transport.
                self.item_query = nn.Linear(2 + MOTOR, SLOTS)
                self.tray_query = nn.Linear(2 + MOTOR, SLOTS)
                text_width += 4
            self.verb = nn.Linear(32, 3)
        else:
            raise ValueError(recipe.fusion)
        self.frames = 4 if recipe.memory == "stack" else 1
        self.fuse = nn.Sequential(
            nn.Linear((width + MOTOR) * self.frames + text_width, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        if recipe.memory in ("gru", "map", "trays"):
            self.gru = nn.GRU(64, 64, batch_first=True)
        elif recipe.memory == "transformer":
            self.history = History()
        elif recipe.memory not in ("none", "stack"):
            raise ValueError(recipe.memory)
        self.control = nn.Sequential(
            nn.Linear(64 if recipe.memory in ("none", "stack") else 128, 96),
            nn.SiLU(),
            nn.Linear(96, 4),
        )

        if recipe.view == "pixels":
            self.cnn = SpatialCNN(recipe.color)
        if recipe.auxiliary:
            self.predict = nn.Linear(64, 5)

    def roles(self, text: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.recipe.language == "bits":
            start = 7 if self.recipe.color else 5
            return text[:, :3], text[:, 3:5], text[:, start : start + 2]
        z = self.language(text)
        item, target = self.read(z).chunk(2, 1)
        return self.verb(z).softmax(1), item.softmax(1), target.softmax(1)

    def forward(self, obs: Tensor, proprio: Tensor, text: Tensor, hidden: Tensor | None):
        # One text embedding per episode. The pixel encoder turns a sequence
        # of patches into four visual features per frame before fusion.
        pixel_logits = None
        if self.recipe.view == "pixels":
            obs, pixel_logits = self.cnn(obs, proprio[:, :, 2])
        fusion = self.recipe.fusion
        if fusion == "roles":
            verb, item, target = self.roles(text)
            place = verb[:, 1:2]
            if self.shared_maps:
                z = torch.cat((verb, item, target * place), 1) * 2
                item_key = item[:, None].expand(-1, obs.shape[1], -1)
                tray_key = target[:, None].expand(-1, obs.shape[1], -1)
                select = self.item_query(torch.cat((item_key, proprio), -1)).softmax(-1)
                deliver = self.tray_query(torch.cat((tray_key, proprio), -1)).softmax(-1)
                features = torch.stack((select, deliver * place[:, None]), 2) @ obs
            else:
                z = verb * 2
                w = torch.stack((item, target * place), 1)
                features = (obs.unflatten(-2, (2, 2)) * w[:, None, :, :, None]).sum(-2)
        else:
            z = self.language(text)
            features = obs
            if fusion in ("dual", "object"):
                weights = self.read(z).view(len(z), 1, 2, 2, 1).softmax(-2)
                features = (obs.unflatten(-2, (2, 2)) * weights).sum(-2)
                if fusion == "object":
                    features = torch.cat((features[:, :, :1], obs[:, :, 2:]), 2)
            elif fusion == "film":
                scale, bias = self.affine(z).chunk(2, 1)
                features = obs.flatten(2) * (1 + scale[:, None]) + bias[:, None]
            elif fusion == "attention":
                q = self.query(torch.cat((z[:, None].expand(-1, obs.shape[1], -1), proprio), 2))
                logits = ((self.keys(obs) + self.slot) * q[:, :, None]).sum(-1)
                features = (obs * logits.softmax(-1).unsqueeze(-1)).sum(2)
        frames = torch.cat((features.flatten(2) * 2, proprio * 2), -1)
        if self.frames > 1:
            if hidden is None:
                hidden = frames.new_zeros((len(z), self.frames - 1, frames.shape[2]))
            window = torch.cat((hidden, frames), 1)
            hidden = window[:, 1 - self.frames :]
            frames = window.unfold(1, self.frames, 1).flatten(2)
        inputs = torch.cat((frames, z[:, None].expand(-1, obs.shape[1], -1)), -1)
        h = self.fuse(inputs)
        if self.recipe.memory in ("gru", "map", "trays"):
            state, hidden = self.gru(h, hidden)
            h = torch.cat((h, state), -1)
        elif self.recipe.memory == "transformer":
            state, hidden = self.history(h, hidden)
            h = torch.cat((h, state), -1)
        geometry = self.predict(state) if self.recipe.auxiliary else None
        return self.control(h), hidden, (geometry, pixel_logits)
