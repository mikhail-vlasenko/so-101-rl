"""Branch learners from the exact same low-success drawer rollout.

Run inside one allocation. Only the initial batch is conditioned on 1-3 wins.
Each learner starts with the same network, decoder, empty Adam state, and
minibatch and collection RNGs. Use the opening part of the main LR schedule.
Exclude batch one when counting new successes. Evaluation uses the shared audit.
"""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import torch
from torchrl.objectives.value.functional import reward2go

from research.drawer_audit import reference_env, trial
from src.evaluation.replay import fingerprint
from src.metrics.episodes import scalars
from src.policy.checkpoint import load_weights, save_config
from src.policy.model import policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config
from src.sim.env import LiftEnv, setup
from src.training.ppo import PPO, action_params, targets

MODES = ("plain", "slow", "actor", "critic", "lambda97")


class Recorded(LiftEnv):
    def reset(self):
        super().reset()
        self.rewards = []

    def step(self, action):
        reward = super().step(action)
        self.rewards.append(reward)
        return reward


def experiences(batch, env):
    valid = batch["valid"].view(env.limit, env.n)
    reward = torch.stack(env.rewards).masked_fill(~valid, 0)
    return reward, env.success.clone()


class SuccessMemory:
    """FIFO of successful complete sequences. Take one extra step after PPO.

    For the actor, weight log likelihood by positive Monte Carlo advantage,
    with no gradient on the width. The critic control fits those same returns.
    """
    def __init__(self, mode, gamma, capacity, seed):
        if mode not in ("actor", "critic"):
            raise ValueError(mode)
        self.mode = mode
        self.gamma = gamma
        self.capacity = capacity
        self.data = None
        self.generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def remember(self, batch, reward, wins):
        if not wins.any():
            return
        fields = batch.select("state", "rgb", "action", "critic", "valid")
        rows = fields.view(reward.shape).transpose(0, 1)[wins].contiguous()
        returns = reward2go(reward[:, wins].T.contiguous(), torch.zeros_like(rows["valid"]),
                            self.gamma, time_dim=1)
        rows["mc"] = returns
        merged = rows if self.data is None else torch.cat((self.data, rows))
        self.data = merged[-self.capacity:]

    def update(self, net, opt, p):
        ids = torch.randperm(len(self.data), generator=self.generator)[:p.batch//net.sequence]
        seq = self.data[ids.to(self.data.device)].transpose(0, 1).flatten(0, 1)
        live = seq["valid"].nonzero().flatten()
        sample = seq[live]
        value = net.critic(sample["critic"]).flatten()
        gap = sample["mc"]-value
        if self.mode == "critic":
            loss = gap.square().mean()
        else:
            positions = live, len(seq)
            mean, _, _, _, logstd, _, _ = net.forward_prepared(
                sample["rgb"], sample["state"], steps=net.sequence, positions=positions)
            loc, scale = action_params(mean, logstd.detach(), sample["action"], net.rho, len(ids), positions)
            weight = gap.detach().clamp_min(0)
            if not weight.any():
                return 0.
            nll = .5*((sample["action"]-loc)/scale).square().sum(1)
            loss = (weight*nll).sum()/weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
        opt.step()
        return loss.detach().item()


@torch.no_grad()
def retarget(batch, metrics, reward, net, p):
    """Change only the first rollout's GAE targets. Never mutate the shared batch."""
    valid = batch["valid"].view_as(reward)
    critics = batch["critic"].view(*reward.shape, -1)
    values = torch.stack([net.critic(row).flatten() for row in critics])
    returns, advantage = targets(reward, values, valid, p, center_by_tick=p.center_by_tick)
    explained = 1-(returns[valid]-values[valid]).var()/returns[valid].var().clamp_min(1e-12)
    adjusted = batch.clone(recurse=False)
    adjusted["value_target"] = returns.flatten()[:, None]
    adjusted["advantage"] = advantage.flatten()[:, None]
    return adjusted, metrics | {"explained_variance": explained}


def branch(folder, mode, env, audit, base, masks, first, updates, signature):
    w = copy.deepcopy(env.w)
    w.run_name = w.drawer.experiment = mode
    p = w.ppo
    if mode == "slow":
        p.lr, p.final_lr = .00008, .00003
    if mode == "lambda97":
        p.gae_lambda = .97
    folder.mkdir()
    save_config(folder, w, "transfer")
    net, decoder = copy.deepcopy(base), copy.deepcopy(masks)
    net.gru.flatten_parameters()
    learner = PPO(net, p)
    opt = torch.optim.Adam([*net.parameters(), *decoder.parameters()], lr=p.lr, fused=True)
    memory = SuccessMemory(mode, p.gamma, p.rehearsal.episodes, w.seed) if mode in ("actor", "critic") else None
    setup(w.seed+1)
    steps = 0
    start = perf_counter()
    with (folder/"train.jsonl").open("w") as log:
        for i in range(updates+1):
            if i == 0:
                batch, metrics, reward, wins = first
                if mode == "lambda97":
                    batch, metrics = retarget(batch, metrics, reward, net, p)
            else:
                batch, metrics = learner.collect(env)
                reward, wins = experiences(batch, env)
            lr = p.lr+(p.final_lr-p.lr)*steps/w.total_steps
            opt.param_groups[0]["lr"] = lr
            if memory:
                memory.remember(batch, reward, wins)
            stats = learner.update(opt, batch, decoder, w.hiwonder.segmentation_weight)
            row = scalars(metrics | stats)
            if i == 0:
                valid = batch["valid"].view_as(reward)
                advantage = batch["advantage"].view_as(reward)
                for lag in (0, 30, 60, 90):
                    index = valid.sum(0)-1-lag
                    eligible = wins & (index >= 0)
                    if eligible.any():
                        row[f"advantage_before_{lag}"] = advantage[index[eligible], eligible].mean().item()
            if memory:
                row["replay_loss"] = memory.update(net, opt, p)
                row["archive"] = len(memory.data)
            steps += int(row["active_steps"])
            row.update(iteration=i+1, steps=steps, lr=lr, seconds=perf_counter()-start)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            del batch
    torch.save(net.state_dict(), folder/"final.pt")
    result, _ = trial(audit, net.eval())
    result.update(mode=mode, seed=w.seed, batch=signature)
    (folder/"audit.json").write_text(json.dumps(result, indent=2))
    print("BRANCH", json.dumps(result), flush=True)


def run(out, parent, seed, updates, modes):
    cfg = config(["recipe=drawer_visual", "lift.drawer.curiosity.method=none", f"lift.seed={seed}",
                  f"lift.init_checkpoint={parent}", "lift.total_steps=9000000"])
    w = cfg.lift
    out.mkdir(parents=True)
    setup(seed)
    env = Recorded(cfg)
    env.reset()
    net = policy(env)
    net.initialize(load_weights(parent), spread_multiplier=w.ppo.init_spread_multiplier)
    masks = Segmentation(net).cuda().to(memory_format=torch.channels_last)
    learner = PPO(net, w.ppo)
    for attempt in range(1, 21):
        batch, metrics = learner.collect(env)
        reward, wins = experiences(batch, env)
        if 1 <= int(wins.sum()) <= 3:
            break
        del batch
    else:
        raise RuntimeError("No 1-3 win rollout in 20 attempts")
    signature = fingerprint([batch["action"], reward, wins])
    meta = dict(attempts=attempt, batch=signature, wins=int(wins.sum()), fresh_updates=updates, modes=modes)
    print("FIRST", json.dumps(meta), flush=True)
    (out/"first.json").write_text(json.dumps(meta))
    audit = reference_env(config(["recipe=drawer", "lift.eval_seed=683017"]), 4)
    for mode in modes:
        branch(out/mode, mode, env, audit, net, masks, (batch, metrics, reward, wins), updates, signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    run(args.out, args.parent, args.seed, args.updates, args.modes)
