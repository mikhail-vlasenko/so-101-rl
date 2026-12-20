"""Exploration from the policy's wrist frames and bounded command stream.

Adaptations of RND, action-conditioned disagreement, ICM, episodic kNN
and RIDE. No policy weights, segmentation, task state or rewards enter
the models. Score the complete rollout against the previous networks.
Use only earlier frames in the same world as episodic memory. The validity
mask excludes post-terminal padding, including it from neither fit nor
normalization. A rollout is one episode per world.

RND predicts a fixed random image embedding. NovelD weights increases in
RND error by episodic distance instead of an exact first-visit test.
Disagreement measures spread
over predictions of change in that embedding. ICM learns an embedding by
predicting the mean command between two frames and rewards forward error.
Impact multiplies displacement in that same inverse-dynamics representation
by episodic novelty. Episodic alone uses frozen random features. These are
comparative PPO bonuses, not calibrated posterior variances.
"""
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("rnd", "noveld", "disagreement", "icm", "episodic", "impact")


def encoder(features):
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
        nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
        nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(32*4*4, features), nn.LayerNorm(features, elementwise_affine=False))


def predictor(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, outputs))


def episodic_distance(z, neighbors):
    """Distance from each arrival to its kth nearest earlier frame, per world."""
    history = z.transpose(0, 1)
    distances = torch.cdist(history, history)
    future = torch.ones(z.size(0), z.size(0), device=z.device, dtype=torch.bool).triu()
    closest = distances.masked_fill_(future, torch.inf).topk(neighbors, largest=False).values
    # Until k neighbors exist, use the furthest one available.
    k = torch.arange(1, z.size(0), device=z.device).clamp_max(neighbors) - 1
    kth = closest[:, 1:].gather(2, k[None, :, None].expand(z.size(1), -1, 1))
    return kth.squeeze(2).T


class VisualCuriosity:
    def __init__(self, cfg, device, seed):
        v = cfg.visual
        if cfg.method not in METHODS:
            raise ValueError(f"Unknown visual method {cfg.method}")
        if (min(cfg.batch, cfg.horizon, cfg.width, cfg.lr, cfg.weight, cfg.cap,
                v.neighbors, v.features, v.scale, v.inverse_weight) <= 0 or cfg.members < 2
                or not 0 < cfg.keep <= 1 or not 0 < v.fit_fraction <= 1):
            raise ValueError("Check visual exploration parameters")
        self.cfg = cfg
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.inverse_features = cfg.method in ("icm", "impact")
        self.models = nn.ModuleDict()
        d = v.features
        # Construct CPU modules without advancing any policy RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.models["encoder"] = encoder(d).requires_grad_(self.inverse_features)
            if cfg.method in ("rnd", "noveld"):
                self.models["student"] = encoder(d)
            if self.inverse_features:
                self.models["inverse"] = predictor(2*d, cfg.width, 6)
            if cfg.method in ("disagreement", "icm"):
                count = cfg.members if cfg.method == "disagreement" else 1
                self.models["heads"] = nn.ModuleList(
                    predictor(d+6*cfg.horizon, cfg.width, d) for _ in range(count))
        self.models.to(device)
        parameters = [p for p in self.models.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(parameters, lr=cfg.lr) if parameters else None

    def encode(self, name, frames):
        return torch.cat([self.models[name](x) for x in frames.split(self.cfg.batch)])

    def forecast(self, z, commands):
        x = torch.cat((z, commands.flatten(1)), 1)
        return torch.stack([head(x) for head in self.models["heads"]])

    @torch.no_grad()
    def score(self, images, last, actions, valid, mode):
        """images[t] precedes actions[t]. Include the final arriving frame."""
        cfg = self.cfg
        from src.train import policy_rgb
        h = 1 if cfg.method in ("rnd", "noveld", "episodic") else cfg.horizon
        steps, worlds = valid.shape
        if steps < h or (cfg.method in ("impact", "episodic", "noveld") and steps < cfg.visual.neighbors):
            raise ValueError("Rollout too short for visual exploration")
        live = valid[h-1:]
        t, w = live.nonzero(as_tuple=True)
        if len(t) == 0:
            return actions.new_zeros(valid.shape), actions.new_zeros(())
        frames = torch.cat((policy_rgb(images.flatten(0, 1), mode), policy_rgb(last, mode)))
        frames = frames.permute(0, 3, 1, 2).mul(2).sub_(1)
        z = self.encode("encoder", frames).view(steps+1, worlds, -1)
        start, end = t*worlds+w, (t+h)*worlds+w
        before, after = z[t, w], z[t+h, w]
        commands = actions.clamp(-1, 1).unfold(0, h, 1)[live].transpose(1, 2)
        delta = after-before
        if cfg.method in ("rnd", "noveld"):
            error = (self.encode("student", frames)-z.flatten(0, 1)).square().mean(1)
            signal = error[end]
            if cfg.method == "noveld":
                surprise = (signal-error[start]).clamp_min(0)
                signal = surprise*episodic_distance(z, cfg.visual.neighbors)[live].log1p()
        elif cfg.method in ("episodic", "impact"):
            dist = episodic_distance(z, cfg.visual.neighbors)[h-1:][live]
            signal = dist.log1p()
            if cfg.method == "impact":
                signal *= delta.square().mean(1).sqrt()
        else:
            prediction = self.forecast(before, commands)
            if cfg.method == "disagreement":
                signal = prediction.var(0, correction=0).mean(1)
            else:
                signal = (prediction[0]-delta).square().mean(1)

        # Pay above-average novelty only. A constant positive offset would
        # reward consuming the entire deadline. Keep the task return separate.
        spread, mean = torch.std_mean(signal, correction=0)
        values = ((signal-mean)/spread.clamp_min(1e-8)*cfg.visual.scale).clamp(0, cfg.cap)
        if cfg.shuffle:
            order = torch.randperm(len(t), device=t.device, generator=self.generator)
            values = values[order]
        bonus = torch.zeros_like(valid, dtype=actions.dtype)
        bonus[h-1:][live] = values
        if self.opt is not None:
            self.fit(frames, start, end, before, after, commands, w, worlds)
        return cfg.weight*bonus, mean

    @torch.enable_grad()
    def fit(self, frames, start, end, before, after, commands, world, worlds):
        cfg = self.cfg
        order = torch.randperm(len(start), generator=self.generator, device=start.device)
        if cfg.method == "disagreement":
            # Keep or omit entire trajectories independently for each predictor.
            keep = torch.rand(cfg.members, worlds, generator=self.generator, device=start.device) < cfg.keep
        count = max(1, int(cfg.visual.fit_fraction*len(order)))
        for rows in order[:count].split(cfg.batch):
            if cfg.method in ("rnd", "noveld"):
                loss = F.mse_loss(self.models["student"](frames[end[rows]]), after[rows])
            else:
                x, y = before[rows], after[rows]
                cmd = commands[rows]
                if self.inverse_features:
                    pair = torch.cat((frames[start[rows]], frames[end[rows]]))
                    first, last = self.models["encoder"](pair).chunk(2)
                    guess = self.models["inverse"](torch.cat((first, last), 1))
                    loss = cfg.visual.inverse_weight * F.mse_loss(guess, cmd.mean(1))
                    if cfg.method == "icm":
                        loss = loss + F.mse_loss(self.forecast(x, cmd)[0], y-x)
                else:
                    error = (self.forecast(x, cmd)-(y-x)).square().mean(2)
                    mask = keep[:, world[rows]]
                    loss = ((error*mask).sum(1)/mask.sum(1).clamp_min(1)).sum()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
