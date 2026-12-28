"""Training-only exploration signals for PPO.

Includes drawer-specific estimators (``Curiosity``) and a task-agnostic
success-gated batch-normalized RND bonus on clean simulator physics state
(``GatedBNRND``). These estimators use simulator state without changing actor
inputs or evaluation. Fit once per valid rollout after scoring and before any
PPO epochs. Cold-start predictors and counts on each run, including policy
transfers.
"""
import math

import torch
from torch import nn


class GatedBNRND:
    """Task-agnostic batch-normalized RND on clean simulator state, gated by success.

    Standardizes clean physics state with running mean/variance (with a 0.01
    std floor so tiny solver jitter cannot act as a noisy TV), scores positive
    batch-standardized RND prediction error, and scales by a linear rolling
    success gate ``clip(1 - rolling_sr / gate_sr, 0, 1)`` so intrinsic bonuses
    shut off automatically once the policy solves the task reliably.
    """

    def __init__(self, cfg, state_dim, device, seed, *, num_groups=1):
        if cfg.method != "rnd_bn_gated":
            raise ValueError(f"Unknown generic curiosity method {cfg.method}")
        if (state_dim < 1 or num_groups < 1 or cfg.weight <= 0 or cfg.cap <= 0 or not 0 < cfg.gate_sr <= 1
                or cfg.gate_window < 1 or cfg.width < 1 or cfg.features < 1
                or cfg.lr <= 0 or cfg.batch < 1 or cfg.epochs < 1
                or not 0 < cfg.update_proportion <= 1):
            raise ValueError("Invalid GatedBNRND curiosity settings")
        self.cfg = cfg
        self.num_groups = num_groups
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 10_000)
        # Build and initialize on CPU inside fork_rng without disturbing caller RNGs.
        with torch.random.fork_rng(devices=[]):
            init_gen = torch.Generator().manual_seed(seed + 10_000)
            self.target = nn.Sequential(
                nn.Linear(state_dim, cfg.width), nn.SiLU(),
                nn.Linear(cfg.width, cfg.features))
            self.predictor = nn.Sequential(
                nn.Linear(state_dim, cfg.width), nn.SiLU(),
                nn.Linear(cfg.width, cfg.width), nn.SiLU(),
                nn.Linear(cfg.width, cfg.features))
            for net in (self.target, self.predictor):
                layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
                for idx, layer in enumerate(layers):
                    gain = math.sqrt(2.0) if idx < len(layers) - 1 else 1.0
                    nn.init.orthogonal_(layer.weight, gain=gain, generator=init_gen)
                    nn.init.zeros_(layer.bias)
            for param in self.target.parameters():
                param.requires_grad_(False)
            self.target.to(self.device)
            self.predictor.to(self.device)
            self.opt = torch.optim.Adam(self.predictor.parameters(), lr=cfg.lr)
        self.obs_mean = torch.zeros(state_dim, device=self.device)
        self.obs_m2 = torch.zeros(state_dim, device=self.device)
        self.obs_count = 0
        self.history = torch.zeros(num_groups, cfg.gate_window, device=self.device)
        self.group_counts = torch.zeros(num_groups, dtype=torch.long, device=self.device)

    def gates(self):
        """Per-group linear success gates in [0, 1] as a (num_groups,) device tensor."""
        n = self.group_counts.clamp(max=self.history.size(1))
        rolling_sr = torch.where(n > 0, self.history.sum(1) / n.clamp_min(1), 0.0)
        return (1.0 - rolling_sr / self.cfg.gate_sr).clamp(0.0, 1.0)

    def gate(self):
        """Current mean linear success gate in [0, 1] across observed groups."""
        seen = self.group_counts > 0
        if not seen.any():
            return torch.ones((), device=self.device)
        return self.gates()[seen].mean()

    def observe_success(self, success_rate, *, wins=None, groups=None):
        """Record rollout success rate (scalar or per goal group) without host sync."""
        if groups is None or self.num_groups == 1:
            slot = self.group_counts[0] % self.history.size(1)
            self.history[0, slot] = success_rate
            self.group_counts[0] += 1
            return
        if wins is None:
            raise ValueError("Per-group success tracking requires per-episode wins")
        w = wins.to(device=self.device, dtype=self.history.dtype)
        g = groups.to(device=self.device, dtype=torch.long)
        totals = torch.zeros(self.num_groups, dtype=self.history.dtype, device=self.device)
        counts = torch.zeros(self.num_groups, dtype=self.history.dtype, device=self.device)
        totals.scatter_add_(0, g, w)
        counts.scatter_add_(0, g, torch.ones_like(w))
        present = counts > 0
        rates = totals / counts.clamp_min(1)
        slots = self.group_counts % self.history.size(1)
        rows = torch.arange(self.num_groups, device=self.device)
        self.history[rows, slots] = torch.where(present, rates, self.history[rows, slots])
        self.group_counts += present.long()

    def _update_obs_stats(self, x):
        n = x.size(0)
        if n == 0:
            return
        batch_mean = x.mean(0)
        batch_m2 = (x - batch_mean).square().sum(0)
        if self.obs_count == 0:
            self.obs_mean.copy_(batch_mean)
            self.obs_m2.copy_(batch_m2)
            self.obs_count = n
            return
        total = self.obs_count + n
        delta = batch_mean - self.obs_mean
        self.obs_mean.add_(delta * (n / total))
        self.obs_m2.add_(batch_m2 + delta.square() * (self.obs_count * n / total))
        self.obs_count = total

    def _normalize(self, x):
        var = self.obs_m2 / max(self.obs_count, 1)
        std = (var + 1e-4).sqrt()
        return ((x - self.obs_mean) / std).clamp(-5.0, 5.0)

    def score(self, trace, valid=None, *, groups=None):
        """Score live post-step physics states (T, N, D) and fit predictor."""
        live = torch.ones(trace.shape[:2], dtype=torch.bool, device=trace.device) if valid is None else valid
        raw_obs = trace[live]
        if raw_obs.numel() == 0:
            raise ValueError("GatedBNRND requires at least one live state")
        first_batch = self.obs_count == 0
        if first_batch:
            self._update_obs_stats(raw_obs)
        x = self._normalize(raw_obs)
        with torch.no_grad():
            target_feat = self.target(x)
            pred_feat = self.predictor(x)
            err = (pred_feat - target_feat).square().mean(-1)
            prediction_loss = err.mean()
            std = err.std(correction=0).clamp_min(1e-6)
            norm = ((err - err.mean()) / std).clamp(0.0, self.cfg.cap)
            if groups is None or self.num_groups == 1:
                gate = self.gate()
                scale = gate
            else:
                g = groups.expand_as(live) if groups.ndim == 1 else groups
                if g.shape != live.shape:
                    raise ValueError("Curiosity groups must match rollout shape")
                scale = self.gates()[g[live].to(device=self.device, dtype=torch.long)]
                gate = scale.mean()
            bonus = torch.zeros(trace.shape[:2], dtype=trace.dtype, device=trace.device)
            bonus[live] = self.cfg.weight * scale * norm
        if not first_batch:
            self._update_obs_stats(raw_obs)
        with torch.enable_grad():
            n = x.size(0)
            keep = max(1, int(round(n * self.cfg.update_proportion)))
            if keep < n:
                sub = torch.randperm(n, generator=self.generator, device=x.device)[:keep]
                train_x, train_target = x[sub], target_feat[sub]
            else:
                train_x, train_target = x, target_feat
            for _ in range(self.cfg.epochs):
                order = torch.randperm(train_x.size(0), generator=self.generator, device=x.device)
                for rows in order.split(self.cfg.batch):
                    pred = self.predictor(train_x[rows])
                    loss = (pred - train_target[rows]).square().mean()
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.opt.step()
        return bonus, prediction_loss, gate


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
