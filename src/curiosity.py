"""Training-only exploration signals for drawer PPO.

Measure disagreement about short action sequences, or count first visits to
physical milestones. Both use the simulator as a source of auxiliary labels.
Neither estimator changes action sampling, actor inputs or evaluation. Fit
once per valid rollout after scoring and before any PPO epochs. Cold-start
predictors and counts on each run, including policy transfers.
"""
import torch
from torch import nn


class InteractionEnsemble:
    """Bootstrap whole worlds. Predict signed movement, handle contact and pinch."""

    def __init__(self, cfg, device, generator):
        self.cfg = cfg
        self.generator = generator
        # Motor feedback, gripper XYZ relative to the pull, slide, velocity,
        # sponge XYZ, and the bounded commands in the forecast interval.
        inputs = 24 + 8 + 6*cfg.horizon
        self.models = nn.ModuleList([
            nn.Sequential(nn.Linear(inputs, cfg.width), nn.SiLU(),
                          nn.Linear(cfg.width, cfg.width), nn.SiLU(),
                          nn.Linear(cfg.width, 4))
            for _ in range(cfg.members)]).to(device)
        self.opt = torch.optim.Adam(self.models.parameters(), lr=cfg.lr)

    def score(self, state, actions, trace, valid):
        h = self.cfg.horizon
        before, after = trace[:-h], trace[h:]
        commands = actions.clamp(-1, 1).unfold(0, h, 1).flatten(2)
        features = torch.cat((state[:len(before)], before[..., :8], commands), 2)
        events = trace[1:, :, 8:].unfold(0, h, 1).amax(-1)
        motion = after[..., [3, 7]] - before[..., [3, 7]]
        target = torch.cat((motion.clamp(-1, 1), events), 2)
        # Each valid column is a prefix. A window is valid iff its last tick is.
        live = valid[h-1:]
        examples = features[live]
        outcomes = target[live]
        with torch.no_grad():
            forecasts = torch.stack([model(examples) for model in self.models])
            spread = forecasts.std(dim=0, correction=0).mean(-1)
            bonus = torch.zeros_like(valid, dtype=state.dtype)
            bonus[h-1:][live] = spread.clamp_max(self.cfg.cap)
            error = (forecasts.mean(0)-outcomes).square().mean()
        with torch.enable_grad():
            keep = torch.rand(len(self.models), valid.size(1), generator=self.generator,
                              device=state.device) < self.cfg.keep
            masks = keep[:, None, :].expand(-1, *live.shape)[:, live]
            order = torch.randperm(len(examples), generator=self.generator, device=state.device)
            for rows in order.split(self.cfg.batch):
                x = examples[rows]
                pred = torch.stack([model(x) for model in self.models])
                losses = (pred-outcomes[rows]).square().mean(-1)
                mask = masks[:, rows]
                loss = ((losses*mask).sum(1)/mask.sum(1).clamp_min(1)).sum()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
        return bonus, error


class Milestones:
    """First passage through travel and lift bins, with optional visit decay.

    The inverse square root approximates uncertainty in a bin with repeated
    observations. This is a coverage heuristic, not a calibrated posterior.
    Each episode can earn each bin at most once. No bonus for oscillation.
    """

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.counts = torch.zeros(2, cfg.bins, device=device)

    def score(self, trace, valid, threshold):
        cfg = self.cfg
        slide = trace[1:, :, 3]
        raised = (trace[1:, :, 7]-trace[:1, :, 7]).clamp_min(0)
        grasp = trace[1:, :, 9]
        eligible = slide.cummax(0).values >= threshold
        progress = torch.stack([slide, raised*grasp*eligible], -1)
        reached = (progress.clamp(0, 1)*cfg.bins).long().cummax(0).values
        weights = torch.ones_like(self.counts)
        if cfg.method == "counts":
            weights = (1+self.counts/cfg.prior).rsqrt()
        values = nn.functional.pad(weights.cumsum(1), (1, 0))
        total = values[0, reached[..., 0]] + values[1, reached[..., 1]]
        bonus = torch.diff(total, dim=0, prepend=torch.zeros_like(total[:1])) * valid
        peak = (reached*valid[..., None]).amax(0)
        levels = torch.arange(cfg.bins, device=trace.device)
        self.counts += (peak.unsqueeze(-1) > levels).sum(0)
        return bonus, bonus.new_zeros(())


class Curiosity:
    def __init__(self, cfg, device, seed):
        if cfg.method not in ("ensemble", "counts", "fixed"):
            raise ValueError(f"Unknown exploration method {cfg.method}")
        if (min(cfg.bins, cfg.prior, cfg.weight, cfg.horizon, cfg.width, cfg.lr, cfg.batch, cfg.cap) <= 0
                or cfg.members < 2 or not 0 < cfg.keep <= 1):
            raise ValueError("Invalid drawer exploration parameters")
        self.cfg = cfg
        self.generator = torch.Generator(device=device).manual_seed(seed)
        # Construct CPU modules without consuming any policy RNG draws.
        with torch.random.fork_rng(devices=[]):
            self.ensemble = InteractionEnsemble(cfg, device, self.generator) if cfg.method == "ensemble" else None
        self.milestones = None if self.ensemble else Milestones(cfg, device)

    def snapshot(self, env):
        d = env.drawer
        relative = env.ee - d.target
        relative[:, 0] += d.position
        xyz = env.xyz.clone()
        xyz[:, 2] -= env.base_z
        # One unit of travel or lift is a complete task displacement.
        return torch.cat((relative/d.travel, (d.position/d.travel)[:, None], d.velocity[:, None],
                          xyz/(env.height-env.base_z)[:, None], d.contact[:, None],
                          env.grasp[:, None]), 1)

    def score(self, state, actions, trace, valid, threshold):
        if self.ensemble:
            bonus, error = self.ensemble.score(state, actions, trace, valid)
        else:
            bonus, error = self.milestones.score(trace, valid, threshold)
        if self.cfg.shuffle:
            values = bonus[valid]
            order = torch.randperm(len(values), device=state.device, generator=self.generator)
            bonus[valid] = values[order]
        return self.cfg.weight*bonus, error
