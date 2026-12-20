"""Training-only exploration signals for drawer PPO.

Forecast physical interaction classes with a categorical posterior or
an ensemble, or count first visits to physical milestones. These estimators
use auxiliary simulator labels without changing actor inputs or evaluation. Fit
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


class InteractionPosterior:
    """Uncertainty about outcomes of a coarse state and command sequence.

    Estimate class probabilities separately for each gripper offset, drawer
    travel and dominant joint command. For Dirichlet parameters a, total N
    and predictive mean p = a/N, the trace of the posterior covariance is
    (1 - sum(p²))/(N+1). Unlike outcome entropy this tends to zero even for
    noisy interactions. Overlapping windows and changing policies make this
    a proxy. All windows in a PPO rollout use the previous posterior.
    """

    CLASSES = 5

    def __init__(self, cfg, device):
        if cfg.grid < 2 or cfg.concentration <= 0 or cfg.motion <= 0:
            raise ValueError("Invalid interaction posterior settings")
        self.cfg = cfg
        # Six joints and two signs, plus a stationary command.
        self.table = torch.full((cfg.grid**4 * 13, self.CLASSES), float(cfg.concentration),
                                device=device)

    def score(self, actions, trace, valid):
        h, bins = self.cfg.horizon, self.cfg.grid
        live = valid[h-1:]
        before, after = trace[:-h][live], trace[h:][live]
        # Resolve one drawer travel to either side of the handle.
        offsets = before[:, :3]/2 + .5
        grid = torch.cat([offsets, before[:, 3:4]], 1)
        x, y, z, slide = (grid*bins).long().clamp(0, bins-1).unbind(1)
        commands = actions.clamp(-1, 1).unfold(0, h, 1).sum(-1)[live]
        peak, joint = commands.abs().max(-1)
        sign = commands.gather(1, joint[:, None]).squeeze(1) > 0
        direction = torch.where(peak > 0, 2*joint + sign, 12)
        index = (((x*bins+y)*bins+z)*bins+slide)*13+direction
        counts = self.table[index]
        n = counts.sum(1)
        p = counts/n[:, None]
        std = ((1-p.square().sum(1)).clamp_min(0)/(n+1)).sqrt()
        bonus = torch.zeros_like(valid, dtype=trace.dtype)
        bonus[h-1:][live] = std.clamp_max(self.cfg.cap)

        # Classify the most advanced interaction in the completed window.
        touch, pinch = trace[1:, :, 8:].unfold(0, h, 1).amax(-1)[live].unbind(1)
        event = touch.long()
        event = torch.where((after[:, 3]-before[:, 3]).abs() >= self.cfg.motion, 2, event)
        event = torch.where(pinch.bool(), 3 + (after[:, 7]-before[:, 7] >= self.cfg.motion), event)
        labels = nn.functional.one_hot(event, self.CLASSES).to(p.dtype)
        self.table.index_add_(0, index, labels)
        return bonus, (p-labels).square().mean()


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
        if cfg.method not in ("ensemble", "dirichlet", "counts", "fixed"):
            raise ValueError(f"Unknown exploration method {cfg.method}")
        if (min(cfg.bins, cfg.prior, cfg.weight, cfg.horizon, cfg.width, cfg.lr, cfg.batch, cfg.cap) <= 0
                or cfg.members < 2 or not 0 < cfg.keep <= 1):
            raise ValueError("Invalid drawer exploration parameters")
        self.cfg = cfg
        self.generator = torch.Generator(device=device).manual_seed(seed)
        # Construct CPU modules without consuming any policy RNG draws.
        with torch.random.fork_rng(devices=[]):
            self.ensemble = InteractionEnsemble(cfg, device, self.generator) if cfg.method == "ensemble" else None
        self.posterior = InteractionPosterior(cfg, device) if cfg.method == "dirichlet" else None
        self.milestones = Milestones(cfg, device) if cfg.method in ("counts", "fixed") else None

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
        elif self.posterior:
            bonus, error = self.posterior.score(actions, trace, valid)
        else:
            bonus, error = self.milestones.score(trace, valid, threshold)
        if self.cfg.shuffle:
            values = bonus[valid]
            order = torch.randperm(len(values), device=state.device, generator=self.generator)
            bonus[valid] = values[order]
        return self.cfg.weight*bonus, error
