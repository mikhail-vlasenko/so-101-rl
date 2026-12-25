"""Stage 1: Multi-task continuous atomic skill pretraining with PPO.

Trains a single skill-conditioned continuous policy ``pi(a | obs, skill_one_hot)``
across all 8 atomic Mini-Workbench skills simultaneously. The saved checkpoint
supplies the "common sense" manipulation prior for Stage 2 sparse transfer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from mini_workbench.env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    NUM_SKILLS,
    OBS_DIM,
    MiniWorkbenchEnv,
)


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class AtomicSkillPolicy(nn.Module):
    """Single multi-task continuous actor-critic with shared trunk and per-skill readout."""

    def __init__(self, obs_dim: int = OBS_DIM, num_skills: int = NUM_SKILLS, act_dim: int = ACT_DIM, hidden: int = 192) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_skills = num_skills
        self.act_dim = act_dim
        in_dim = obs_dim + num_skills

        self.actor_trunk = nn.Sequential(
            _ortho_init(nn.Linear(in_dim, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.actor_heads = _ortho_init(nn.Linear(hidden, num_skills * act_dim), 0.01)
        # Per-skill learnable log-std so each atomic skill tightens cleanly
        self.log_std = nn.Parameter(torch.full((num_skills, act_dim), -0.5))

        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(in_dim, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, 1), 1.0),
        )

    def _actor_mean(self, x: torch.Tensor, skill_idx: torch.Tensor) -> torch.Tensor:
        h = self.actor_trunk(x)
        all_means = self.actor_heads(h).view(-1, self.num_skills, self.act_dim)
        gather_idx = skill_idx.view(-1, 1, 1).expand(-1, 1, self.act_dim)
        return torch.tanh(all_means.gather(1, gather_idx).squeeze(1))

    def _dist_and_value(self, obs: torch.Tensor, skill_idx: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        one_hot = torch.nn.functional.one_hot(skill_idx, num_classes=self.num_skills).to(obs.dtype)
        x = torch.cat([obs, one_hot], dim=-1)
        mean = self._actor_mean(x, skill_idx)
        log_std = self.log_std[skill_idx].clamp(-1.8, 0.3)
        std = log_std.exp()
        return Normal(mean, std), self.critic_net(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor, skill_idx: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(skill_idx, num_classes=self.num_skills).to(obs.dtype)
        x = torch.cat([obs, one_hot], dim=-1)
        return self._actor_mean(x, skill_idx)

    def sample_and_value(
        self, obs: torch.Tensor, skill_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self._dist_and_value(obs, skill_idx)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value

    def evaluate(
        self, obs: torch.Tensor, skill_idx: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self._dist_and_value(obs, skill_idx)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value


@dataclass(frozen=True)
class Stage1Config:
    seed: int = 0
    envs_per_skill: int = 16
    rollout_steps: int = 40
    num_updates: int = 500
    lr: float = 1.5e-3
    final_lr: float = 2.0e-4
    gamma: float = 0.96
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.012
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 512
    hidden: int = 192
    randomize_layout: bool = False


@torch.no_grad()
def evaluate_atomic_policy(
    policy: AtomicSkillPolicy,
    episodes_per_skill: int = 64,
    seed: int = 999,
    max_steps: int = 16,
    randomize_layout: bool = False,
) -> dict[str, float]:
    """Measure deterministic end-of-macro-step success rate of each atomic skill."""
    policy.eval()
    results: dict[str, float] = {}
    for s_idx, skill_name in enumerate(ATOMIC_SKILLS):
        env = MiniWorkbenchEnv(
            num_envs=episodes_per_skill,
            task_name=skill_name,
            seed=seed + s_idx,
            max_steps=max_steps,
            randomize_layout=randomize_layout,
        )
        obs = env.reset()
        skill_t = torch.full((episodes_per_skill,), s_idx, dtype=torch.long)
        last_success = np.zeros(episodes_per_skill, dtype=bool)
        for _ in range(max_steps):
            act = policy.act_deterministic(torch.from_numpy(obs), skill_t).numpy()
            obs, _, _, info = env.step(act, auto_reset=False)
            last_success = info["success"]
        results[skill_name] = float(last_success.mean())
    policy.train()
    return results


def train_atomic_policy(cfg: Stage1Config, out_dir: str | Path) -> dict[str, object]:
    """Train Stage 1 multi-task atomic policy and save checkpoint + eval metrics."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    envs = [
        MiniWorkbenchEnv(
            num_envs=cfg.envs_per_skill,
            task_name=skill,
            seed=cfg.seed * 100 + i,
            randomize_layout=cfg.randomize_layout,
        )
        for i, skill in enumerate(ATOMIC_SKILLS)
    ]
    total_envs = cfg.envs_per_skill * NUM_SKILLS
    skill_ids_np = np.repeat(np.arange(NUM_SKILLS, dtype=np.int64), cfg.envs_per_skill)
    skill_ids_t = torch.from_numpy(skill_ids_np)

    policy = AtomicSkillPolicy(hidden=cfg.hidden)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    obs_list = [e.reset() for e in envs]
    obs_np = np.concatenate(obs_list, axis=0)

    T = cfg.rollout_steps
    buf_obs = torch.zeros((T, total_envs, OBS_DIM), dtype=torch.float32)
    buf_act = torch.zeros((T, total_envs, ACT_DIM), dtype=torch.float32)
    buf_logp = torch.zeros((T, total_envs), dtype=torch.float32)
    buf_rew = torch.zeros((T, total_envs), dtype=torch.float32)
    buf_done = torch.zeros((T, total_envs), dtype=torch.float32)
    buf_val = torch.zeros((T, total_envs), dtype=torch.float32)

    t0 = time.perf_counter()
    for update in range(1, cfg.num_updates + 1):
        frac = 1.0 - (update - 1) / max(1, cfg.num_updates - 1)
        lr_now = cfg.final_lr + (cfg.lr - cfg.final_lr) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        for t in range(T):
            obs_t = torch.from_numpy(obs_np)
            with torch.no_grad():
                act_t, logp_t, val_t = policy.sample_and_value(obs_t, skill_ids_t)
            buf_obs[t] = obs_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_val[t] = val_t

            act_np = act_t.numpy()
            next_obs_parts = []
            rew_parts = []
            done_parts = []
            for s_idx, env in enumerate(envs):
                lo = s_idx * cfg.envs_per_skill
                hi = lo + cfg.envs_per_skill
                no, rw, dn, _ = env.step(act_np[lo:hi], auto_reset=True)
                next_obs_parts.append(no)
                rew_parts.append(rw)
                done_parts.append(dn.astype(np.float32))
            obs_np = np.concatenate(next_obs_parts, axis=0)
            buf_rew[t] = torch.from_numpy(np.concatenate(rew_parts, axis=0))
            buf_done[t] = torch.from_numpy(np.concatenate(done_parts, axis=0))

        with torch.no_grad():
            _, last_val = policy._dist_and_value(torch.from_numpy(obs_np), skill_ids_t)

        # Compute GAE
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(total_envs, dtype=torch.float32)
        for t in reversed(range(T)):
            next_nonterminal = 1.0 - buf_done[t]
            next_val = last_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + cfg.gamma * next_val * next_nonterminal - buf_val[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Per-skill advantage normalization prevents easy skills' return scale
        # from drowning out slower skills (like 2D randomized pick_block).
        adv_norm = adv.clone()
        for s_idx in range(NUM_SKILLS):
            lo = s_idx * cfg.envs_per_skill
            hi = lo + cfg.envs_per_skill
            sl = adv_norm[:, lo:hi]
            adv_norm[:, lo:hi] = (sl - sl.mean()) / (sl.std() + 1e-8)

        # Flatten batch
        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv_norm.reshape(-1)
        b_ret = ret.reshape(-1)
        b_skill = skill_ids_t.unsqueeze(0).expand(T, total_envs).reshape(-1)
        batch_size = b_obs.shape[0]

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(batch_size)
            for start in range(0, batch_size, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                new_logp, ent, new_val = policy.evaluate(b_obs[mb], b_skill[mb], b_act[mb])
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb]
                pi_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pi_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimizer.step()

        if update % 50 == 0 or update == cfg.num_updates:
            eval_res = evaluate_atomic_policy(
                policy,
                episodes_per_skill=64,
                seed=1000 + update,
                randomize_layout=cfg.randomize_layout,
            )
            mean_sr = float(np.mean(list(eval_res.values())))
            min_sr = float(np.min(list(eval_res.values())))
            elapsed = time.perf_counter() - t0
            print(
                f"[Stage 1] update={update:3d}/{cfg.num_updates} "
                f"steps={update * T * total_envs:,} elapsed={elapsed:.1f}s "
                f"mean_sr={mean_sr:.3f} min_sr={min_sr:.3f}",
                flush=True,
            )

    final_eval = evaluate_atomic_policy(
        policy,
        episodes_per_skill=128,
        seed=7777,
        max_steps=16,
        randomize_layout=cfg.randomize_layout,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "atomic_policy.pt"
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "hidden": cfg.hidden,
            "obs_dim": OBS_DIM,
            "num_skills": NUM_SKILLS,
            "act_dim": ACT_DIM,
            "skills": list(ATOMIC_SKILLS),
            "seed": cfg.seed,
            "randomize_layout": cfg.randomize_layout,
            "eval_16ticks": final_eval,
        },
        ckpt_path,
    )
    summary = {
        "checkpoint": str(ckpt_path),
        "randomize_layout": cfg.randomize_layout,
        "elapsed_sec": time.perf_counter() - t0,
        "total_steps": cfg.num_updates * T * total_envs,
        "eval_16ticks": final_eval,
        "mean_success": float(np.mean(list(final_eval.values()))),
        "min_success": float(np.min(list(final_eval.values()))),
    }
    (out_path / "stage1_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_atomic_policy(ckpt_path: str | Path) -> AtomicSkillPolicy:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    policy = AtomicSkillPolicy(
        obs_dim=data["obs_dim"],
        num_skills=data["num_skills"],
        act_dim=data["act_dim"],
        hidden=data["hidden"],
    )
    policy.load_state_dict(data["state_dict"])
    policy.eval()
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 atomic multi-task policy.")
    parser.add_argument("--out", type=str, default="outputs/mini_workbench/stage1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--randomize-layout", action="store_true")
    args = parser.parse_args()
    cfg = Stage1Config(
        seed=args.seed,
        num_updates=args.updates,
        hidden=args.hidden,
        randomize_layout=args.randomize_layout,
    )
    summary = train_atomic_policy(cfg, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
