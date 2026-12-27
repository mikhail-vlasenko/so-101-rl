"""Supervised 24-D probes over frozen text features, independent of desk actions.

Only the normalized bottleneck is exported to the controller. The readout
predicts task family and primary object independently so an unseen combination
can receive probability mass. Contrastive batches keep a protected pair
together only if both requests are eligible for this training fold.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.followup import probe

from .data import ACTIONS, CACHE, CANON, FAMILY, FLAGS, ITEM, TASKS, bank, dataset

DIM = probe.DIM
FAMILIES = torch.tensor(FAMILY)
ITEMS = torch.tensor(ITEM)
STEPS = 320
BATCH = 128
ROOT = CACHE / "matrix"


@dataclass(frozen=True)
class Setting:
    backbone: str = "small"
    arch: str = "linear"
    loss: str = "similarity"
    authors: str = "all"


LINEAR = Setting()
RES = replace(LINEAR, arch="residual")
FUSED = replace(RES, backbone="fusion")
ATTN = replace(FUSED, arch="attention")
POSITION = replace(ATTN, arch="position")
GRID = {
    "small": LINEAR,
    "mini": replace(LINEAR, backbone="mini"),
    "base": replace(LINEAR, backbone="base"),
    "e5": replace(LINEAR, backbone="e5"),
    "fusion": replace(LINEAR, backbone="fusion"),
    "res_small": RES,
    "res": FUSED,
    "attention": ATTN,
    "position": POSITION,
    "position_geometry": replace(POSITION, loss="geometry"),
    "position_contrast": replace(POSITION, loss="contrast"),
    "position_joint": replace(POSITION, loss="joint"),
    "matched": replace(FUSED, loss="matched"),
    "position_matched": replace(POSITION, loss="matched"),
    "ce": replace(FUSED, loss="ce"),
    "rich": replace(FUSED, loss="rich"),
    "contrast": replace(FUSED, loss="contrast"),
    "geometry": replace(FUSED, loss="geometry"),
    "distill": replace(FUSED, loss="distill"),
    "joint": replace(FUSED, loss="joint"),
    "joint_attention": replace(ATTN, loss="joint"),
    "attention_rich": replace(ATTN, loss="rich"),
    "attention_distill": replace(ATTN, loss="distill"),
}
SCALE = {
    f"scale_{label}": replace(LINEAR, authors=label)
    for label in ("1", "4", "16", "strong", "light", "mix", "budget")
}
SETTINGS = GRID | SCALE


@lru_cache(maxsize=1)
def corpus():
    rows = dataset()
    prompts = bank.prompts()[:10].ravel().tolist()
    expected = [r.text for r in rows] + list(CANON) + prompts
    if not np.array_equal(np.load(ROOT / "texts.npy"), expected):
        raise ValueError("Rebuild dataset embeddings")
    return rows


@lru_cache(maxsize=6)
def table(name):
    if name == "fusion":
        return F.normalize(torch.cat([table(k) for k in ("small", "mini", "base", "e5")], dim=-1))
    return torch.from_numpy(np.load(ROOT / f"{name}.npy", mmap_mode="c"))


def choose(rows, seed, omit, label):
    eligible = [i for i, r in enumerate(rows) if r.split == "train" and r.task != omit]
    rng = np.random.default_rng([seed, 851])
    speakers = sorted({rows[i].author for i in eligible})
    if label == "all":
        return eligible
    strong = [s for s in speakers if int(s[1:]) % 2]
    light = [s for s in speakers if not int(s[1:]) % 2]
    rng.shuffle(strong)
    rng.shuffle(light)
    mixed = [s for pair in zip(strong, light, strict=True) for s in pair]
    if seed % 2 == 0:
        mixed = [s for pair in zip(light, strong, strict=True) for s in pair]
    if label.isdecimal():
        chosen = set(mixed[: int(label)])
        return [i for i in eligible if rows[i].author in chosen]
    # Same per-intent budget for the two tiers and a balanced mixed subset.
    if label == "budget":
        chosen = set(speakers)
        limit = 183
    else:
        chosen = set({"strong": strong, "light": light, "mix": mixed[:12]}[label])
        limit = 135
    selected = []
    for task in TASKS:
        if task == omit:
            continue
        subset = [i for i in eligible if rows[i].task == task and rows[i].author in chosen]
        count = limit + int(label == "budget" and len(selected) < 9 * 184)
        selected.extend(rng.choice(subset, count, replace=False).tolist())
    return sorted(selected)


def twins(rows):
    pairs = {}
    for i, r in enumerate(rows):
        if r.twin:
            pairs.setdefault(r.twin, []).append(i)
    return torch.tensor(
        [pair for pair in pairs.values() if len(pair) == 2], dtype=torch.long
    ).reshape(-1, 2)


class Reader(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("center", torch.zeros(width))
        self.linear = nn.Linear(width, DIM)
        if cfg.arch != "linear":
            self.residual = nn.Sequential(
                nn.LayerNorm(width),
                nn.Dropout(0.20),
                nn.Linear(width, 128),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(128, DIM),
            )
        if cfg.arch in ("attention", "position"):
            self.keys = nn.Linear(384, 4, bias=False)
            self.project = nn.Linear(384 * 4, DIM, bias=False)
        self.read = nn.Linear(DIM, 11)
        if cfg.loss in ("joint", "rich"):
            self.aux = nn.Linear(DIM, len(ACTIONS) + len(FLAGS))

    def forward(self, x, tokens=None):
        x = (x - self.center) * x.size(-1) ** 0.5
        if self.training and self.cfg.arch != "linear":
            x = F.dropout(x + 0.035 * torch.randn_like(x), 0.12)
        out = self.linear(x)
        if self.cfg.arch != "linear":
            out = out + self.residual(x)
        if self.cfg.arch in ("attention", "position"):
            mask = tokens.abs().sum(-1) > 0
            values = tokens.float() * 384**0.5
            keys = self.keys(values)
            if self.cfg.arch == "position":
                # Opposite positional preferences in each pair of heads.
                # Normalize by real length so batch padding has no effect.
                position = mask.cumsum(1) / mask.sum(1, keepdim=True)
                keys = keys + position[..., None] * keys.new_tensor([-6, 6, -3, 3])
            attention = keys.masked_fill(~mask[..., None], -torch.inf).softmax(1)
            pooled = attention.transpose(1, 2) @ values
            out = out + self.project(pooled.flatten(1))
        return F.normalize(out)

    def logits(self, z):
        family, item = self.read(5 * z).split((9, 2), -1)
        return family[:, FAMILIES] + item[:, ITEMS]


def contrastive(z, y):
    cosine = (z @ z.T) / 0.12
    other = ~torch.eye(len(y), dtype=torch.bool)
    positive = (y[:, None] == y) & other
    normalizer = torch.logsumexp(cosine.masked_fill(~other, -torch.inf), 1)
    return ((normalizer[:, None] - cosine) * positive).sum() / positive.sum().clamp_min(1)


def matched_loss(logits, y, omit):
    # Only teach a distinction where both alternatives were observed.
    # A B-left example when A-left is withheld must not teach left => B.
    # Sum probability over items or sides when its contrast is missing.
    unpaired_item = FAMILIES[y] == FAMILIES[omit]
    unpaired_side = (ITEMS[y] == ITEMS[omit]) & ((FAMILIES[y] == 1) | (FAMILIES[y] == 2))
    exact = y[:, None] == torch.arange(len(TASKS))
    either_item = FAMILIES[y, None] == FAMILIES
    either_side = (ITEMS[y, None] == ITEMS) & ((FAMILIES == 1) | (FAMILIES == 2))
    accepted = (
        exact | (unpaired_item[:, None] & either_item) | (unpaired_side[:, None] & either_side)
    )
    return -logits.log_softmax(1).masked_fill(~accepted, -torch.inf).logsumexp(1).mean()


def objective(reader, z, x, y, rich, teacher, omit):
    cfg = reader.cfg
    logits = reader.logits(z)
    if cfg.loss in ("matched", "partial"):
        loss = matched_loss(logits, y, omit)
        if cfg.loss == "partial":
            loss = 0.75 * loss + 0.25 * F.cross_entropy(logits, y)
    else:
        loss = F.cross_entropy(logits, y)
    if cfg.loss in ("similarity", "rich"):
        labels = torch.stack([FAMILIES[y], ITEMS[y]], 1)
        overlap = (labels[:, None] == labels).float().mean(-1) * 2 - 1
        loss = loss + 2 * (z @ z.T - overlap).square().mean()
    if cfg.loss in ("joint", "rich"):
        loss = loss + F.binary_cross_entropy_with_logits(reader.aux(5 * z), rich)
    if cfg.loss in ("joint", "contrast"):
        loss = loss + 0.45 * contrastive(z, y)
    if cfg.loss in ("joint", "distill"):
        loss = loss + 4 * (1 - (z * teacher).sum(-1)).mean()
    if cfg.loss in ("joint", "geometry"):
        native = F.normalize(x - reader.center)
        loss = loss + 2 * ((z @ z.T) - (native @ native.T)).square().mean()
    return loss


def fit(cfg, seed, omit):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rows = corpus()
    source = choose(rows, seed, omit, cfg.authors)
    examples = [rows[i] for i in source]
    y = torch.tensor([r.task for r in examples])
    rich = torch.tensor([r.labels() for r in examples], dtype=torch.float)
    pairs = twins(examples)
    x = table(cfg.backbone)[source]
    reader = Reader(x.shape[1], cfg)
    reader.center.copy_(x.mean(0))
    # The historical teacher was trained without this combination. Never
    # evaluate an omitted canonical target to build the training batch.
    teacher = torch.zeros(len(source), DIM)
    indices = torch.as_tensor(source)
    if cfg.loss in ("joint", "distill"):
        previous = probe.load("linear", seed, omit, bank.SIZES[-1]).encoder
        with torch.no_grad():
            teacher = previous(table("small")[len(rows) + y])
    optim = torch.optim.AdamW(reader.parameters(), lr=0.003, weight_decay=0.08)
    generator = torch.Generator().manual_seed(seed)
    for step in range(STEPS):
        if step == 3 * STEPS // 4:
            optim.param_groups[0]["lr"] = 0.0008
        idx = torch.randint(len(source), (BATCH,), generator=generator)
        if len(pairs):
            idx[: BATCH // 2] = pairs[
                torch.randint(len(pairs), (BATCH // 4,), generator=generator)
            ].flatten()
        tokens = None
        if cfg.arch in ("attention", "position"):
            tokens = table("tokens")[indices[idx]]
        z = reader(x[idx], tokens)
        loss = objective(reader, z, x[idx], y[idx], rich[idx], teacher[idx], omit)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(reader.parameters(), 1, error_if_nonfinite=True)
        optim.step()
    return reader.eval(), len(source)


@torch.inference_mode()
def infer(reader, indices):
    ids = torch.as_tensor(indices)
    x = table(reader.cfg.backbone)
    result = []
    for batch in ids.split(256):
        tokens = table("tokens")[batch] if reader.cfg.arch in ("attention", "position") else None
        result.append(reader(x[batch], tokens))
    z = torch.cat(result)
    return z, reader.logits(z)
