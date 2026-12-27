"""Train verifiers offline. No gradients, termination or corrections reach actors.

Every fit uses identical draws from the nominal streams. Paired training
replaces one quarter by the perturbed replay. Hindsight replaces a different
quarter by the nominal physics scored under another instruction. A physically
achieved alternate goal counts as positive even if unintentional.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from mini_workbench.followup.probe import DIM, Encoder
from mini_workbench.followup.train import load

from .collect import CHUNKS, batch, join, policies, read
from .text import CACHE
from .traces import Inputs, Labels, Trace


@dataclass(frozen=True)
class Config:
    view: str = "rgb32"
    paired: bool = False
    hindsight: bool = False
    aux: bool = False
    independent: bool = False
    proprio: bool = True
    readout: str = "early"


PLAIN = Config()
BOTH = replace(PLAIN, paired=True, hindsight=True)
HIGH = replace(BOTH, view="rgb64")
GRID = {
    "head": Config(view="head"),
    "shared": Config(view="shared"),
    "motor": Config(view="motor"),
    "vision": Config(proprio=False),
    "plain": PLAIN,
    "paired": replace(PLAIN, paired=True),
    "hindsight": replace(PLAIN, hindsight=True),
    "both": BOTH,
    "aux": replace(BOTH, aux=True),
    "high": HIGH,
    "high_aux": replace(HIGH, aux=True),
    "reader": replace(HIGH, independent=True),
    "reader_aux": replace(HIGH, independent=True, aux=True),
    "state": replace(BOTH, view="state"),
    "high_paired": replace(HIGH, hindsight=False),
    "blind": replace(HIGH, hindsight=False, readout="blind"),
    "dot": replace(HIGH, readout="dot"),
    "reader_dot": replace(HIGH, independent=True, readout="dot"),
}
UPDATES = 800


def features(inputs: Inputs, cfg: Config):
    if cfg.view == "head":
        return inputs.hidden
    if cfg.view == "motor":
        return inputs.motor
    visual = {
        "shared": inputs.shared,
        "rgb32": inputs.rgb32,
        "rgb64": inputs.rgb64,
        "state": inputs.state,
    }[cfg.view]
    if not cfg.proprio:
        return visual
    return torch.cat((visual, inputs.motor), -1)


class Verifier(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.view == "head":
            self.head = nn.Sequential(nn.Linear(width + DIM, 48), nn.SiLU(), nn.Linear(48, 1))
        else:
            extra = DIM if cfg.readout == "early" else 0
            self.mix = nn.Sequential(nn.Linear(width + extra, 64), nn.SiLU())
            self.memory = nn.GRU(64, 64, batch_first=True)
            outputs = DIM + 1 if cfg.readout == "dot" else 1
            self.head = nn.Sequential(nn.Linear(64 + extra, 48), nn.SiLU(), nn.Linear(48, outputs))
            if cfg.aux:
                self.physical = nn.Linear(64, 5)

    def forward(self, x, z):
        goal = z[:, None].expand(-1, x.size(1), -1)
        if self.cfg.view == "head":
            return self.head(torch.cat((x, goal), -1)).squeeze(-1), None
        early = self.cfg.readout == "early"
        merged = self.mix(torch.cat((x, goal), -1) if early else x)
        state, _ = self.memory(merged)
        out = self.head(torch.cat((state, goal), -1) if early else state)
        logits = out[..., 0]
        if self.cfg.readout == "dot":
            # Separate evidence for completion from compatibility with the request.
            logits = logits + (out[..., 1:] * goal).sum(-1)
        return logits, self.physical(state) if self.cfg.aux else None


def encoders(job):
    reader = Encoder("mlp")
    reader.load_state_dict(torch.load(CACHE / job.run / "reader.pt", weights_only=True))
    actor, _ = load(job)
    return actor.encoder, reader.requires_grad_(False)


def fit_one(cfg, seed, base: Trace, hard: Trace, other, alt: Labels, encoder):
    torch.manual_seed(seed)
    source = features(base.inputs, cfg)
    n = len(source)
    model = Verifier(source.shape[-1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    text = [base.text]
    physical = [source]
    targets = [base.labels]
    if cfg.paired:
        text.append(hard.text)
        physical.append(features(hard.inputs, cfg))
        targets.append(hard.labels)
    if cfg.hindsight:
        text.append(other)
        physical.append(source)
        targets.append(alt)
    x = torch.cat(physical)
    goal = encoder(torch.cat(text)) * 3
    labels = join(targets)
    for i in range(UPDATES):
        if i == 3 * UPDATES // 4:
            opt.param_groups[0]["lr"] = 0.001
        idx = torch.randint(n, (48,), generator=rng)
        draw = torch.randint(4, (48,), generator=rng)
        if cfg.paired:
            idx[draw == 1] += n
        if cfg.hindsight:
            idx[draw == 2] += n * (1 + cfg.paired)
        logits, aux = model(x[idx], goal[idx])
        loss = F.binary_cross_entropy_with_logits(logits, labels.complete[idx].float())
        if cfg.aux:
            loss = loss + 0.3 * F.mse_loss(aux, labels.auxiliary[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def fit(job):
    torch.set_num_threads(1)
    start = monotonic()
    data = [read(job, f"train{i}") for i in range(CHUNKS)]
    base, hard, other, alt = zip(*data, strict=True)
    base, hard, other, alt = batch(base), batch(hard), torch.cat(other), join(alt)
    del data
    readers = encoders(job)
    for name, cfg in GRID.items():
        model = fit_one(cfg, job.seed, base, hard, other, alt, readers[int(cfg.independent)])
        torch.save(model.state_dict(), CACHE / job.run / f"{name}.weights")
    return job.run, round(monotonic() - start, 2)


def restore(job, name, inputs):
    cfg = GRID[name]
    model = Verifier(features(inputs, cfg).size(-1), cfg)
    model.load_state_dict(torch.load(CACHE / job.run / f"{name}.weights", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(fit, policies()):
            print(item, flush=True)
