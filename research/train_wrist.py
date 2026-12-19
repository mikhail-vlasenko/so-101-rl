"""Time-limited asymmetric PPO from scratch or saved wrist weights. Run from repository root."""
from time import perf_counter

START = perf_counter()

import copy
import json
from pathlib import Path
import argparse

from omegaconf import OmegaConf
import torch
from torch import nn

from research.wrist import Wrist, config


class Correction(nn.Module):
    """Learn a residual action from wrist RGB, joint feedback and the base action.

    The auxiliary branch predicts geometry from the shared features. Its
    labels never enter either actor and inference skips the prediction.
    """
    def __init__(self, size, state_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*(size//4)**2, 128), nn.LayerNorm(128), nn.SiLU())
        self.control = nn.Sequential(nn.Linear(128+state_dim+6, 256), nn.SiLU(),
                                     nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 6))
        self.geometry = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)


class Policy(nn.Module):
    def __init__(self, size, state_dim, critic_dim, p, alignment):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*(size//8)**2, 64), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(64+state_dim, 128), nn.ELU(),
                                   nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 6), nn.Tanh())
        self.critic = nn.Sequential(nn.Linear(critic_dim, 256), nn.ELU(),
                                    nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.logstd = nn.Parameter(torch.full((6,), p.std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)
        self.correction = Correction(size, state_dim) if alignment else None
        self.scale = p.correction_scale if alignment else 0.

    def predict(self, rgb, state):
        pixels = (rgb.permute(0, 3, 1, 2)-0.5)*2
        visual = self.image(pixels)
        base = self.actor(torch.cat([visual, state], 1))
        if self.correction is None:
            return base, None, visual
        features = self.correction.encoder(pixels)
        delta = self.correction.control(torch.cat([features, state, base], 1))
        return (base+self.scale*delta).clamp(-1, 1), features, visual

    def mean(self, rgb, state):
        return self.predict(rgb, state)[0]

    def initialize(self, weights):
        if self.correction is not None and "correction.encoder.0.weight" not in weights:
            # Preserve the old value function exactly until PPO fits the new features.
            weights["critic.0.weight"] = nn.functional.pad(weights["critic.0.weight"], (0, 8))
            for name, value in self.correction.state_dict().items():
                weights["correction."+name] = value
        self.load_state_dict(weights)

    def logp(self, mean, action):
        z = (action-mean) / self.logstd.exp()
        return -0.5*z.square().sum(-1)-self.logstd.sum()


def policy(env):
    state, critic = env.observe()
    w = env.w
    return Policy(w.size, state.size(1), critic.size(1), w.ppo, w.alignment).cuda().to(
        memory_format=torch.channels_last)


@torch.no_grad()
def collect(env, net):
    env.reset()
    w, p = env.w, env.w.ppo
    images = torch.empty((w.horizon, env.n, w.size, w.size, 3), device="cuda")
    data = []
    for frame in images:
        frame.copy_(env.rgb)
        state, critic = env.observe()
        mean = net.mean(frame, state)
        act = mean + torch.randn_like(mean)*net.logstd.exp()
        logp = net.logp(mean, act)
        val = net.critic(critic).squeeze(1)
        reward = env.step(act)
        data.append((state, critic, act, logp, val, reward, env.grasp,
                     env.xyz[:, 2].clone(), env.success))
    env.check()
    state, critic, act, logp, val, rew, grip, z, won = map(torch.stack, zip(*data))
    # Every rollout ends at a true episode boundary.
    advantages = torch.empty_like(val)
    gae = next_value = 0.
    for i in reversed(range(w.horizon)):
        delta = rew[i] + p.gamma*next_value - val[i]
        gae = delta + p.gamma*p.gae_lambda*gae
        advantages[i] = gae
        next_value = val[i]
    returns = val + advantages
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    metrics = torch.stack([rew.sum(0).mean(), grip.any(0).float().mean(),
                           ((z >= env.height) & grip).any(0).float().mean(),
                           won[-1].float().mean(), z.amax(0).mean()])
    batch = [x.flatten(0, 1) for x in (images, state, critic, act, logp, returns, advantages)]
    return batch, metrics


def update(net, opt, batch, p):
    count = batch[0].size(0)
    assert count % p.batch == 0
    stats = []
    for _ in range(p.epochs):
        for index in torch.randperm(count, device="cuda").split(p.batch):
            rgb, state, critic, act, old, target, adv = (x[index] for x in batch)
            mean, features, _ = net.predict(rgb, state)
            logp = net.logp(mean, act)
            ratio = (logp-old).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(1-p.clip, 1+p.clip)*adv)
            value_loss = (net.critic(critic).squeeze(1)-target).square().mean()
            loss = -surrogate.mean()+p.value_weight*value_loss-p.entropy*net.logstd.sum()
            geometry_loss = loss.new_zeros(())
            if net.correction is not None:
                estimate = net.correction.geometry(features)
                geometry_loss = (estimate-critic[:, -8:]).square().mean()
                loss = loss + p.geometry_weight*geometry_loss
            with torch.no_grad():
                kl = (ratio-1-(logp-old)).mean()
                stats.append(torch.stack([loss, net.logstd.exp().mean(), kl, geometry_loss]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
            opt.step()
    return torch.stack(stats).mean(0)


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


def arguments(*, evaluation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory for this wrist run")
    parser.add_argument("--latency", choices=("true", "false"), help="override wrist timing simulation")
    if evaluation:
        parser.add_argument("--checkpoint", help="evaluate just one checkpoint in the run directory")
        parser.add_argument("--lift", choices=("policy", "recovery"),
                            help="run full lift episodes with or without empty-gripper recovery")
    else:
        parser.add_argument("--init", help="path to initial wrist weights")
        parser.add_argument("--dr", type=float, help="wrist observation randomization scale")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    if args.latency is not None:
        args.overrides.append("wrist.latency.enabled="+args.latency)
    if not evaluation:
        if args.init is not None:
            args.overrides.append("wrist.init_checkpoint="+json.dumps(args.init))
        if args.dr is not None:
            args.overrides.append(f"wrist.dr.scale={args.dr}")
    return args


def transfer_checker(cfg, env, net):
    """Fit the two visual encoders to the original policy on paired wrist images."""
    w = cfg.wrist
    if not w.checker.enabled or not w.init_checkpoint or not w.alignment:
        raise ValueError("Checker transfer needs a coarse-table alignment checkpoint and a checker")
    coarse = copy.deepcopy(cfg)
    coarse.wrist.checker.enabled = False
    reference = Wrist(coarse)
    teacher = copy.deepcopy(net).eval().requires_grad_(False)
    params = [*net.image.parameters(), *net.correction.encoder.parameters()]
    opt = torch.optim.Adam(params, lr=w.checker.transfer_lr, fused=True)
    for batch in range(w.checker.transfer_batches):
        rows = []
        with torch.no_grad():
            env.reset()
            # Include student mistakes after the initial teacher demonstrations.
            student = torch.arange(env.n, device="cuda") < env.n*batch/w.checker.transfer_batches
            for _ in range(w.horizon):
                state, _ = env.observe()
                rgb = reference.paired_frame(env)
                action, features, base = teacher.predict(rgb, state)
                rows.append((env.rgb.clone(), state, action, base, features))
                mean = torch.where(student[:, None], net.mean(env.rgb, state), action)
                env.step(mean + torch.randn_like(mean)*net.logstd.exp())
            env.check()
            data = [torch.cat(x) for x in zip(*rows, strict=True)]
        for _ in range(w.ppo.epochs):
            errors = []
            for idx in torch.randperm(len(data[0]), device="cuda").split(w.ppo.batch):
                rgb, state, action, base, features = [x[idx] for x in data]
                pred, hidden, visual = net.predict(rgb, state)
                error = (action-pred).square().mean()
                loss = error + (visual-base).square().mean() + (hidden-features).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward(inputs=params)
                opt.step()
                errors.append(error.detach())
        print("checker transfer", batch+1, "action RMSE", torch.stack(errors).mean().sqrt().item(), flush=True)


def train(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    w = cfg.wrist
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    if w.updates is not None and (type(w.updates) is not int or w.updates < 1):
        raise ValueError("wrist.updates must be a positive integer or null")
    if type(w.checker.transfer_batches) is not int or w.checker.transfer_batches < 0:
        raise ValueError("wrist.checker.transfer_batches must be a nonnegative integer")
    OmegaConf.save(w, out / 'config.yaml', resolve=True)
    setup(w.seed)
    env = Wrist(cfg)
    env.reset()
    net = policy(env)
    if w.init_checkpoint is not None:
        net.initialize(torch.load(w.init_checkpoint, weights_only=True))
    if w.checker.transfer_batches:
        transfer_checker(cfg, env, net)
    if w.alignment:
        groups = [dict(params=[*net.critic.parameters(), *net.correction.parameters(), net.logstd]),
                  dict(params=[*net.image.parameters(), *net.actor.parameters()])]
    else:
        groups = [dict(params=net.parameters())]
    opt = torch.optim.Adam(groups, lr=w.ppo.lr, fused=True)
    torch.save(net.state_dict(), out/'initial.pt')
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"startup {start-START:.3f}s", flush=True)
    elapsed = 0.
    longest = 0.
    checkpoint = 60
    iteration = 0
    with (out / 'train.jsonl').open('w') as log:
        while True:
            if w.updates is None:
                if elapsed + longest >= w.seconds:
                    break
                progress = elapsed/w.seconds
            else:
                if iteration >= w.updates:
                    break
                progress = iteration/max(1, w.updates-1)
            iteration += 1
            batch, metrics = collect(env, net)
            lr = w.ppo.lr + (w.ppo.final_lr-w.ppo.lr)*progress
            opt.param_groups[0]["lr"] = lr
            if w.alignment:
                opt.param_groups[1]["lr"] = lr*w.ppo.base_lr_ratio
            stats = update(net, opt, batch, w.ppo)
            del batch
            values = torch.cat([metrics, stats]).tolist()
            now = perf_counter()-start
            steps = w.worlds*w.horizon*iteration
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now, lr=lr)
            row.update(zip(['return', 'grasp', 'high', 'success', 'peak_z', 'loss', 'std',
                            'kl', 'geometry_loss'], values, strict=True))
            record = json.dumps(row, allow_nan=False)
            print(record, file=log, flush=True)
            if iteration <= 3 or iteration % 10 == 0:
                print(record, flush=True)
            if now >= checkpoint:
                torch.save(net.state_dict(), out/f"step{iteration}.pt")
                checkpoint += 60
            longest = max(longest, now-elapsed)
            elapsed = now
    torch.save(net.state_dict(), out/'final.pt')
    print(record, flush=True)


if __name__ == "__main__":
    args = arguments()
    train(args.run, config(args.overrides))
