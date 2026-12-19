"""Time-limited asymmetric PPO from scratch. Run from repository root."""
from time import perf_counter

START = perf_counter()

import json
from pathlib import Path
import argparse

from omegaconf import OmegaConf
import torch
from torch import nn

from research.wrist import Wrist, config


class Policy(nn.Module):
    def __init__(self, size, state_dim, critic_dim, std):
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
        self.logstd = nn.Parameter(torch.full((6,), std).log())
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)

    def mean(self, rgb, state):
        features = self.image((rgb.permute(0, 3, 1, 2)-0.5)*2)
        return self.actor(torch.cat([features, state], 1))

    def logp(self, mean, action):
        z = (action-mean) / self.logstd.exp()
        return -0.5*z.square().sum(-1)-self.logstd.sum()


def policy(env):
    state, critic = env.observe()
    w = env.w
    return Policy(w.size, state.size(1), critic.size(1), w.ppo.std).cuda().to(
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
    for _ in range(p.epochs):
        for index in torch.randperm(count, device="cuda").split(p.batch):
            rgb, state, critic, act, old, target, adv = (x[index] for x in batch)
            logp = net.logp(net.mean(rgb, state), act)
            ratio = (logp-old).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(1-p.clip, 1+p.clip)*adv)
            value_loss = (net.critic(critic).squeeze(1)-target).square().mean()
            loss = -surrogate.mean()+p.value_weight*value_loss-p.entropy*net.logstd.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
            opt.step()
    return torch.stack([loss.detach(), net.logstd.detach().exp().mean()])


def setup(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory for this wrist run")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    return parser.parse_args()


def train(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    w = cfg.wrist
    if w.seconds <= 0 or w.size % 8 or not (1 <= w.hold_ticks <= w.horizon):
        raise ValueError("Check training duration, resolution and hold length")
    OmegaConf.save(w, out / 'config.yaml')
    setup(w.seed)
    env = Wrist(cfg)
    env.reset()
    net = policy(env)
    opt = torch.optim.Adam(net.parameters(), lr=w.ppo.lr, fused=True)
    torch.save(net.state_dict(), out/'initial.pt')
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"startup {start-START:.3f}s", flush=True)
    elapsed = 0.
    longest = 0.
    checkpoint = 60
    iteration = 0
    with (out / 'train.jsonl').open('w') as log:
        while elapsed + longest < w.seconds:
            iteration += 1
            batch, metrics = collect(env, net)
            stats = update(net, opt, batch, w.ppo)
            del batch
            values = torch.cat([metrics, stats]).tolist()
            now = perf_counter()-start
            steps = w.worlds*w.horizon*iteration
            row = dict(iteration=iteration, seconds=now, steps=steps, sps=steps/now)
            row.update(zip(['return','grasp','high','success','peak_z','loss','std'], values))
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
