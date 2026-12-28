"""One recurrent RGB actor. Only the reference path consumes discrete fields.

Dynamic heads mix learned image maps, or attend directly to
the 8x8 CNN grid. Query generation is causal, using the previous GRU state.
Each query returns a position and strength. The default uses four queries.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mini_workbench.transfer.pixels import DEFAULT_MAPS, SpatialCNN
from mini_workbench.transfer.sensors import MOTOR

from .bank import SIZES
from .probe import DIM, Encoder


@dataclass(frozen=True)
class Config:
    language: str = "linear"
    size: int = SIZES[-1]
    tune: bool = False
    vision: str = "queries"
    skip: bool = False
    full: bool = False
    loaded_start: bool = False


BASE = Config()
GRID = {
    "linear": BASE,
    "small": replace(BASE, size=SIZES[0]),
    "medium": replace(BASE, size=SIZES[1]),
    "linear_tune": replace(BASE, tune=True),
    "mlp": replace(BASE, language="mlp"),
    "mlp_tune": replace(BASE, language="mlp", tune=True),
    "raw": replace(BASE, language="raw"),
    "slots": replace(BASE, language="slots", vision="roles"),
    "slots_generic": replace(BASE, language="slots"),
    "late": replace(BASE, vision="late"),
    "film": replace(BASE, vision="film"),
    "cross": replace(BASE, vision="cross"),
    "skip": replace(BASE, skip=True),
    "full": replace(BASE, full=True),
    "both": replace(BASE, skip=True, full=True),
    "loaded": replace(BASE, loaded_start=True),
}


class Capacity(NamedTuple):
    hidden: int = 64
    maps: int = DEFAULT_MAPS


BASE_CAPACITY = Capacity()


class Output(NamedTuple):
    action: Tensor
    hidden: Tensor
    done: Tensor
    geometry: Tensor
    masks: Tensor
    weights: Tensor | None


class Policy(nn.Module):
    def __init__(self, cfg: Config, seed: int, capacity: Capacity = BASE_CAPACITY):
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(seed)
        h, maps = capacity
        if cfg.vision != "queries" and maps != DEFAULT_MAPS:
            raise ValueError("Variable map counts require learned spatial queries")
        self.cnn = SpatialCNN(False, maps)
        context = 3 * maps + MOTOR + DIM
        width = h * 3 // 2
        self.fuse = nn.Sequential(
            nn.Linear(context, width), nn.SiLU(), nn.Linear(width, h), nn.SiLU()
        )
        self.gru = nn.GRUCell(h, h)
        self.predict = nn.Linear(h, 5)
        # Common submodules get identical initial weights across ablations.
        self.query = (
            nn.Linear(DIM + MOTOR + h, maps * maps) if cfg.vision in ("queries", "cross") else None
        )
        if cfg.vision == "roles":
            self.item_query = nn.Linear(2 + MOTOR, 4)
            self.tray_query = nn.Linear(2 + MOTOR, 4)
        if cfg.vision == "film":
            self.modulate = nn.Linear(DIM, 32)
        if cfg.vision == "cross":
            self.keys = nn.Linear(4, 4)
            self.value = nn.Linear(4, 1)
        torch.manual_seed(seed + 1000)
        self.control = nn.Sequential(
            nn.Linear(h + DIM * cfg.skip, width), nn.SiLU(), nn.Linear(width, 4)
        )
        torch.manual_seed(seed + 2000)
        done_dim = context if cfg.full else DIM * cfg.skip
        self.completion = nn.Sequential(
            nn.Linear(h + done_dim, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)
        )
        if cfg.language == "raw":
            self.raw = nn.Linear(384, DIM)
        elif cfg.language != "slots":
            self.encoder = Encoder(cfg.language).requires_grad_(cfg.tune)

    def goal(self, text: Tensor):
        if self.cfg.language == "slots":
            return F.pad(text * 2, (0, DIM - 7))
        if self.cfg.language == "raw":
            return F.normalize(self.raw(text * 32), dim=-1) * 3
        return self.encoder(text) * 3

    def query_goal(self, text: Tensor, z: Tensor):
        return z

    def forward(self, obs: Tensor, proprio: Tensor, text: Tensor, hidden: Tensor | None):
        z = self.goal(text)
        query_goal = self.query_goal(text, z)
        cnn = self.cnn
        x = obs.float() / 128 - 1
        if self.cfg.vision == "film":
            scale, bias = self.modulate(z)[:, None, None].chunk(2, -1)
            logits = cnn.conv[2](F.silu(cnn.conv[0](x) * (1 + scale) + bias))
        else:
            logits = cnn.conv(x)
        maps, masks = cnn.pool(logits, proprio[:, :, 2])
        if self.cfg.vision == "cross":
            features = logits[..., :4].sigmoid()
            keys = self.keys(features).transpose(-1, -2)
            values = torch.cat(
                (cnn.grid.expand(*features.shape[:-1], 2) * 2, self.value(features)), dim=-1
            )
        if hidden is None:
            hidden = z.new_zeros((len(z), self.gru.hidden_size))
        states, contexts, attention = [], [], []
        for t in range(obs.shape[1]):
            p = proprio[:, t]
            visual = maps[:, t]
            if self.query is not None:
                q = self.query(torch.cat((query_goal, p, hidden), -1)).reshape(
                    -1, cnn.maps, cnn.maps
                )
                if self.cfg.vision == "cross":
                    weights = (q @ keys[:, t] * 0.5).softmax(-1)
                    visual = weights @ values[:, t]
                else:
                    weights = q.softmax(-1)
                    visual = weights @ visual
                attention.append(weights)
            elif self.cfg.vision == "roles":
                select = self.item_query(torch.cat((text[:, 3:5], p), -1)).softmax(-1)
                deliver = self.tray_query(torch.cat((text[:, 5:7], p), -1)).softmax(-1)
                visual = torch.stack((select, deliver * text[:, 1:2]), 1) @ visual
                visual = F.pad(visual, (0, 0, 0, 2))
            context = torch.cat((visual.flatten(1) * 2, p * 2, z), -1)
            hidden = self.gru(self.fuse(context), hidden)
            states.append(hidden)
            contexts.append(context)
        state = torch.stack(states, 1)
        head = (
            torch.cat((state, z[:, None].expand(-1, len(states), -1)), -1)
            if self.cfg.skip
            else state
        )
        read = torch.cat((state, torch.stack(contexts, 1)), -1) if self.cfg.full else head
        return Output(
            self.control(head),
            hidden,
            self.completion(read).squeeze(-1),
            self.predict(state),
            masks,
            torch.stack(attention, 1) if attention else None,
        )
