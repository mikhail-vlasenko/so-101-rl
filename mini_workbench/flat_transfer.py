"""Flat end-to-end continuous transfer with an extended one-hot task vector.

No discrete skill router and no frozen low-level skills:
- Stage 1 trains ONE flat continuous actor-critic ``pi(a | obs, one_hot(9))``
  on the 8 atomic skills (slots ``0..7``), keeping slot ``8`` (the unseen
  compositional task slot) unused with zero-initialized input weights.
- Stage 2 activates slot ``8`` (``[0, ..., 0, 1]``) and fine-tunes ALL weights
  of the single continuous network end-to-end under terminal-success-only
  sparse rewards, alongside from-scratch controls (``scratch_ppo``,
  ``scratch_rnd``).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from mini_workbench.curiosity import EpisodicNovelty, RNDBatchNorm, RNDDecaying
from mini_workbench.env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    NUM_SKILLS,
    OBS_DIM,
    EnvStateSnapshot,
    MiniWorkbenchEnv,
)
from mini_workbench.metrics import BottleneckSummary, EvalPoint, summarize_run


TOTAL_TASK_SLOTS = NUM_SKILLS + 1  # slots 0..7 = atomic skills, slot 8 = unseen compositional task
COMP_SLOT_IDX = NUM_SKILLS

FLAT_METHODS: tuple[str, ...] = (
    "scratch_ppo",
    "scratch_rnd",
    "scratch_rnd_bn",
    "transfer_ppo",
    "transfer_rnd_bn",
    "transfer_rnd_bn_gated",
    "transfer_rnd_bn_gated_sil",
    "transfer_rnd",
    "transfer_rnd_slow",
    "transfer_re3_gated",
    "transfer_rnd_sil",
    "transfer_go_explore",
    "transfer_jumpstart_sil",
)


def _ortho(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class FlatMultitaskPolicy(nn.Module):
    """Single flat continuous actor-critic taking ``(obs, task_one_hot[9])``.

    Uses one shared continuous motor head ``(dx, dy, grip)`` so activating the
    unseen compositional slot ``8`` reuses the full pretrained trunk and motor
    head directly without any router or frozen sub-policies.
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_slots: int = TOTAL_TASK_SLOTS,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_slots = num_slots
        self.act_dim = act_dim
        in_dim = obs_dim + num_slots

        self.actor_in = _ortho(nn.Linear(in_dim, hidden), np.sqrt(2.0))
        self.actor_body = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, act_dim), 0.01),
        )
        # Global learnable log_std (shared across tasks; reset on Stage 2 transfer)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.4))

        self.v_ext = nn.Sequential(
            _ortho(nn.Linear(in_dim, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )
        self.v_int = nn.Sequential(
            _ortho(nn.Linear(in_dim, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )

        # Keep the unseen compositional slot column zero-initialized so Stage 1
        # never drifts it and Stage 2 starts neutrally on the pretrained trunk.
        with torch.no_grad():
            self.actor_in.weight[:, obs_dim + COMP_SLOT_IDX].zero_()

    def _concat(self, obs: torch.Tensor, slot_idx: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(slot_idx, num_classes=self.num_slots).to(obs.dtype)
        return torch.cat([obs, one_hot], dim=-1)

    def mean_action(self, obs: torch.Tensor, slot_idx: torch.Tensor) -> torch.Tensor:
        x = self._concat(obs, slot_idx)
        return torch.tanh(self.actor_body(self.actor_in(x)))

    def forward(
        self, obs: torch.Tensor, slot_idx: torch.Tensor
    ) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        x = self._concat(obs, slot_idx)
        mean = torch.tanh(self.actor_body(self.actor_in(x)))
        std = self.log_std.clamp(-2.0, 0.25).exp().expand_as(mean)
        return Normal(mean, std), self.v_ext(x).squeeze(-1), self.v_int(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor, slot_idx: torch.Tensor) -> torch.Tensor:
        return self.mean_action(obs, slot_idx)

    def reset_for_transfer(self, init_log_std: float = -0.35) -> None:
        """Prepare a Stage 1 policy for Stage 2 sparse fine-tuning.

        - Zeroes the unseen slot column in ``actor_in`` so slot 8 starts cleanly
          on the pretrained representation without random weight injection.
        - Re-initializes both critics (Stage 2 sparse values differ from Stage 1).
        - Resets exploration ``log_std`` so the transferred policy explores cleanly.
        """
        with torch.no_grad():
            self.actor_in.weight[:, self.obs_dim + COMP_SLOT_IDX].zero_()
            self.log_std.fill_(init_log_std)
        for net in (self.v_ext, self.v_int):
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    gain = 1.0 if m.out_features == 1 else np.sqrt(2.0)
                    _ortho(m, gain)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)


class ContinuousSuccessBuffer:
    """Stores successful continuous trajectories ``(obs, act, R_mc)`` for SIL."""

    def __init__(self, max_transitions: int = 16_384) -> None:
        self.max_transitions = max_transitions
        self.obs = np.zeros((max_transitions, OBS_DIM), dtype=np.float32)
        self.act = np.zeros((max_transitions, ACT_DIM), dtype=np.float32)
        self.ret = np.zeros(max_transitions, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_episode(
        self, ep_obs: list[np.ndarray], ep_act: list[np.ndarray], ep_rew: list[float], gamma: float
    ) -> None:
        g = 0.0
        returns: list[float] = []
        for r in reversed(ep_rew):
            g = r + gamma * g
            returns.append(g)
        returns.reverse()
        for o, a, r_mc in zip(ep_obs, ep_act, returns):
            self.obs[self.ptr] = o
            self.act[self.ptr] = a
            self.ret[self.ptr] = r_mc
            self.ptr = (self.ptr + 1) % self.max_transitions
            self.size = min(self.size + 1, self.max_transitions)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = min(batch_size, self.size)
        idx = rng.integers(0, self.size, size=n)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.ret[idx]),
        )


class NovelStateArchive:
    """Task-agnostic Go-Explore-lite archive of diverse high-novelty simulator states.

    Stores non-terminal states with high raw RND error that are distinct in raw
    observation space (``L2 >= min_obs_dist``). Sampling weights inversely by
    ``sqrt(visits + 1)`` so newly discovered frontier states get explored promptly.
    """

    def __init__(self, capacity: int = 256, min_obs_dist: float = 0.35) -> None:
        self.capacity = capacity
        self.min_obs_dist = min_obs_dist
        self.obs_arr = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.snaps: list[EnvStateSnapshot | None] = [None] * capacity
        self.novelty = np.zeros(capacity, dtype=np.float32)
        self.visits = np.zeros(capacity, dtype=np.int32)
        self.size = 0

    def admit_batch(
        self,
        obs_flat: np.ndarray,
        raw_err: np.ndarray,
        non_done_mask: np.ndarray,
        step_snaps: list[EnvStateSnapshot],
        num_envs: int,
        top_k: int = 32,
    ) -> int:
        scores = np.where(non_done_mask, raw_err, -1.0)
        valid_n = int(np.sum(scores > 0.0))
        if valid_n == 0:
            return 0
        k = min(top_k, valid_n)
        cand_idx = np.argpartition(scores, -k)[-k:]
        cand_idx = cand_idx[np.argsort(scores[cand_idx])[::-1]]

        admitted = 0
        for flat_i in cand_idx:
            score = float(scores[flat_i])
            if score <= 0.0:
                break
            obs_c = obs_flat[flat_i]
            if self.size > 0:
                dists = np.linalg.norm(self.obs_arr[: self.size] - obs_c[None, :], axis=-1)
                if float(dists.min()) < self.min_obs_dist:
                    continue
            t_idx, env_i = divmod(int(flat_i), num_envs)
            snap_c = step_snaps[t_idx].take_one(env_i)
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                # Evict the most-visited state (tie-broken by lowest recorded novelty)
                evict_score = self.visits.astype(np.float64) - 1e-3 * self.novelty.astype(np.float64)
                slot = int(np.argmax(evict_score))
            self.obs_arr[slot] = obs_c
            self.snaps[slot] = snap_c
            self.novelty[slot] = score
            self.visits[slot] = 0
            admitted += 1
        return admitted

    def sample_snapshots(self, count: int, rng: np.random.Generator) -> list[EnvStateSnapshot]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty NovelStateArchive")
        weights = 1.0 / np.sqrt(self.visits[: self.size].astype(np.float64) + 1.0)
        probs = weights / weights.sum()
        chosen = rng.choice(self.size, size=count, replace=True, p=probs)
        out: list[EnvStateSnapshot] = []
        for idx in chosen:
            i = int(idx)
            self.visits[i] += 1
            snap = self.snaps[i]
            assert snap is not None
            out.append(snap)
        return out


@dataclass(frozen=True)
class FlatStage1Config:
    seed: int = 0
    randomize_layout: bool = False
    envs_per_skill: int = 16
    rollout_steps: int = 40
    num_updates: int = 700
    lr: float = 1.2e-3
    final_lr: float = 2.0e-4
    gamma: float = 0.96
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 512
    hidden: int = 256


@torch.no_grad()
def evaluate_flat_stage1(
    policy: FlatMultitaskPolicy,
    episodes_per_skill: int = 64,
    seed: int = 999,
    max_steps: int = 24,
    randomize_layout: bool = False,
) -> dict[str, float]:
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
        slot_t = torch.full((episodes_per_skill,), s_idx, dtype=torch.long)
        last_succ = np.zeros(episodes_per_skill, dtype=bool)
        for _ in range(max_steps):
            act = policy.act_deterministic(torch.from_numpy(obs), slot_t).numpy()
            obs, _, _, info = env.step(act, auto_reset=False)
            last_succ = info["success"]
        results[skill_name] = float(last_succ.mean())
    policy.train()
    return results


def train_flat_stage1(cfg: FlatStage1Config, out_dir: str | Path) -> dict[str, object]:
    """Train Stage 1 single flat continuous policy on slots 0..7 (leaving slot 8 unused)."""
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
    slot_ids_t = torch.from_numpy(np.repeat(np.arange(NUM_SKILLS, dtype=np.int64), cfg.envs_per_skill))

    policy = FlatMultitaskPolicy(hidden=cfg.hidden)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    obs_np = np.concatenate([e.reset() for e in envs], axis=0)
    T = cfg.rollout_steps
    buf_obs = torch.zeros((T, total_envs, OBS_DIM))
    buf_act = torch.zeros((T, total_envs, ACT_DIM))
    buf_logp = torch.zeros((T, total_envs))
    buf_rew = torch.zeros((T, total_envs))
    buf_done = torch.zeros((T, total_envs))
    buf_val = torch.zeros((T, total_envs))

    t0 = time.perf_counter()
    for update in range(1, cfg.num_updates + 1):
        frac = 1.0 - (update - 1) / max(1, cfg.num_updates - 1)
        lr_now = cfg.final_lr + (cfg.lr - cfg.final_lr) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        for t in range(T):
            obs_t = torch.from_numpy(obs_np)
            with torch.no_grad():
                dist, v_e, _ = policy(obs_t, slot_ids_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)
            buf_obs[t] = obs_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_val[t] = v_e

            act_np = act_t.numpy()
            next_parts, rew_parts, done_parts = [], [], []
            for s_idx, env in enumerate(envs):
                lo = s_idx * cfg.envs_per_skill
                hi = lo + cfg.envs_per_skill
                no, rw, dn, _ = env.step(act_np[lo:hi], auto_reset=True)
                next_parts.append(no)
                rew_parts.append(rw)
                done_parts.append(dn.astype(np.float32))
            obs_np = np.concatenate(next_parts, axis=0)
            buf_rew[t] = torch.from_numpy(np.concatenate(rew_parts, axis=0))
            buf_done[t] = torch.from_numpy(np.concatenate(done_parts, axis=0))

        with torch.no_grad():
            _, last_val, _ = policy(torch.from_numpy(obs_np), slot_ids_t)

        adv = torch.zeros_like(buf_rew)
        gae = torch.zeros(total_envs)
        for t in reversed(range(T)):
            nt = 1.0 - buf_done[t]
            nv = last_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + cfg.gamma * nv * nt - buf_val[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + buf_val

        # Per-skill advantage normalization
        adv_norm = adv.clone()
        for s_idx in range(NUM_SKILLS):
            lo = s_idx * cfg.envs_per_skill
            hi = lo + cfg.envs_per_skill
            sl = adv_norm[:, lo:hi]
            adv_norm[:, lo:hi] = (sl - sl.mean()) / (sl.std() + 1e-8)

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv_norm.reshape(-1)
        b_ret = ret.reshape(-1)
        b_slot = slot_ids_t.unsqueeze(0).expand(T, total_envs).reshape(-1)
        batch_size = b_obs.shape[0]

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(batch_size)
            for s in range(0, batch_size, cfg.minibatch_size):
                mb = perm[s : s + cfg.minibatch_size]
                dist, new_v, _ = policy(b_obs[mb], b_slot[mb])
                new_logp = dist.log_prob(b_act[mb]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1)
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb]
                loss = -torch.min(surr1, surr2).mean() + cfg.vf_coef * 0.5 * ((new_v - b_ret[mb]) ** 2).mean() - cfg.ent_coef * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        # Keep slot 8 column strictly zero after Stage 1
        with torch.no_grad():
            policy.actor_in.weight[:, OBS_DIM + COMP_SLOT_IDX].zero_()

        if update % 100 == 0 or update == cfg.num_updates:
            ev = evaluate_flat_stage1(policy, episodes_per_skill=64, seed=1000 + update, randomize_layout=cfg.randomize_layout)
            print(
                f"[Flat Stage 1] update={update:4d}/{cfg.num_updates} steps={update * T * total_envs:,} "
                f"elapsed={time.perf_counter() - t0:.1f}s mean_sr={np.mean(list(ev.values())):.3f} "
                f"min_sr={np.min(list(ev.values())):.3f}",
                flush=True,
            )

    final_ev = evaluate_flat_stage1(policy, episodes_per_skill=128, seed=7777, max_steps=24, randomize_layout=cfg.randomize_layout)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "flat_stage1.pt"
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "hidden": cfg.hidden,
            "obs_dim": OBS_DIM,
            "num_slots": TOTAL_TASK_SLOTS,
            "act_dim": ACT_DIM,
            "randomize_layout": cfg.randomize_layout,
            "seed": cfg.seed,
            "eval_24ticks": final_ev,
        },
        ckpt,
    )
    summary = {
        "checkpoint": str(ckpt),
        "randomize_layout": cfg.randomize_layout,
        "elapsed_sec": time.perf_counter() - t0,
        "total_steps": cfg.num_updates * T * total_envs,
        "eval_24ticks": final_ev,
        "mean_success": float(np.mean(list(final_ev.values()))),
        "min_success": float(np.min(list(final_ev.values()))),
    }
    (out / "flat_stage1_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_flat_stage1(ckpt_path: str | Path) -> FlatMultitaskPolicy:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pol = FlatMultitaskPolicy(
        obs_dim=data["obs_dim"],
        num_slots=data["num_slots"],
        act_dim=data["act_dim"],
        hidden=data["hidden"],
    )
    pol.load_state_dict(data["state_dict"])
    return pol


@dataclass(frozen=True)
class FlatStage2Config:
    task_name: str
    method: str
    seed: int = 0
    randomize_layout: bool = False
    total_env_steps: int = 2_000_000
    eval_every_steps: int = 80_000
    eval_episodes: int = 64
    num_envs: int = 64
    rollout_steps: int = 64
    max_episode_steps: int | None = None
    # Continuous exploration: AR(1) persistence rho (0 = white noise; 0.7 = smooth sweeping motions)
    ar1_rho: float = 0.70
    init_log_std: float = -0.35
    # PPO + KL-adaptive LR (mirrors SO-101 ppo_fixes)
    lr: float = 3.0e-4
    min_lr: float = 5.0e-5
    max_lr: float = 1.5e-3
    desired_kl: float = 0.015
    kl_stop: float = 0.045
    gamma_ext: float = 0.99
    gamma_int: float = 0.97
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    ppo_epochs: int = 4
    minibatch_size: int = 512
    # Curiosity (scored every tick on raw obs)
    rnd_coef: float = 0.04
    rnd_bn_coef: float = 0.04
    rnd_slow_update_prop: float = 0.0625  # 1/16 batch (256 frames / update), Burda-style slow fit
    re3_coef: float = 0.12
    re3_stride: int = 4  # push state to episodic memory every 4 ticks to keep k-NN crisp & fast
    re3_gate_sr: float = 0.50
    # Go-Explore-lite novel-state reset archive
    go_explore_prob: float = 0.50
    go_explore_capacity: int = 256
    go_explore_min_dist: float = 0.35
    # Stage-1 Jump-Start exploration rollouts
    jumpstart_prob: float = 0.50
    jumpstart_chunk_steps: int = 16
    jumpstart_noise_std: float = 0.08
    # SIL settings
    sil_updates_per_iter: int = 4
    sil_batch_size: int = 256
    sil_coef: float = 0.5
    sil_gate_sr: float = 0.85
    hidden: int = 128


@torch.no_grad()
def evaluate_flat_stage2(
    policy: FlatMultitaskPolicy,
    task_name: str,
    episodes: int = 64,
    seed: int = 9001,
    randomize_layout: bool = False,
    max_steps: int | None = None,
) -> float:
    env = MiniWorkbenchEnv(
        num_envs=episodes,
        task_name=task_name,
        seed=seed,
        max_steps=max_steps,
        randomize_layout=randomize_layout,
    )
    obs = env.reset()
    slot_t = torch.full((episodes,), COMP_SLOT_IDX, dtype=torch.long)
    solved = np.zeros(episodes, dtype=bool)
    active = np.ones(episodes, dtype=bool)
    for _ in range(env.max_steps):
        if not np.any(active):
            break
        act = policy.act_deterministic(torch.from_numpy(obs), slot_t).numpy()
        obs, _, done, info = env.step(act, auto_reset=False)
        solved |= active & info["success"]
        active &= ~done
    return float(solved.mean())


def _ar1_log_prob(
    mean: torch.Tensor,
    std: torch.Tensor,
    actions: torch.Tensor,
    prev_noise: torch.Tensor,
    has_prev: torch.Tensor,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact conditional Gaussian log-prob and entropy for AR(1) exploration noise."""
    if rho <= 0.0:
        dist = Normal(mean, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1)
    scale = float(np.sqrt(1.0 - rho * rho))
    cond_mean = torch.where(has_prev.unsqueeze(-1), mean + rho * prev_noise, mean)
    cond_std = torch.where(has_prev.unsqueeze(-1), std * scale, std)
    dist = Normal(cond_mean, cond_std)
    return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1)


def run_flat_stage2(
    cfg: FlatStage2Config,
    stage1_ckpt: str | Path | None = None,
    stage1_policy: FlatMultitaskPolicy | None = None,
) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """Run one flat end-to-end continuous Stage 2 seed (slot 8 active)."""
    if cfg.method not in FLAT_METHODS:
        raise ValueError(f"Unknown method {cfg.method!r}; expected one of {FLAT_METHODS}")

    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 33_333)

    is_transfer = cfg.method.startswith("transfer_")
    guide_policy: FlatMultitaskPolicy | None = None
    if is_transfer:
        if stage1_policy is not None:
            policy = FlatMultitaskPolicy(hidden=stage1_policy.actor_in.out_features)
            policy.load_state_dict(stage1_policy.state_dict())
        else:
            if stage1_ckpt is None:
                raise ValueError("Transfer method requires stage1_ckpt or stage1_policy")
            policy = load_flat_stage1(stage1_ckpt)
        if cfg.method == "transfer_jumpstart_sil":
            guide_policy = FlatMultitaskPolicy(hidden=policy.actor_in.out_features)
            guide_policy.load_state_dict(policy.state_dict())
            guide_policy.eval()
            for p in guide_policy.parameters():
                p.requires_grad_(False)
        policy.reset_for_transfer(init_log_std=cfg.init_log_std)
    else:
        policy = FlatMultitaskPolicy(hidden=cfg.hidden)
        with torch.no_grad():
            policy.log_std.fill_(cfg.init_log_std)

    lr_now = cfg.lr
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr_now, eps=1e-5)

    use_rnd = cfg.method in ("scratch_rnd", "transfer_rnd", "transfer_rnd_slow", "transfer_rnd_sil")
    use_rnd_bn = cfg.method in (
        "scratch_rnd_bn",
        "transfer_rnd_bn",
        "transfer_rnd_bn_gated",
        "transfer_rnd_bn_gated_sil",
        "transfer_go_explore",
        "transfer_jumpstart_sil",
    )
    use_rnd_bn_gate = cfg.method in (
        "transfer_rnd_bn_gated",
        "transfer_rnd_bn_gated_sil",
        "transfer_go_explore",
        "transfer_jumpstart_sil",
    )
    use_re3 = cfg.method == "transfer_re3_gated"
    use_sil = cfg.method in ("transfer_rnd_sil", "transfer_rnd_bn_gated_sil", "transfer_jumpstart_sil")
    use_go_explore = cfg.method == "transfer_go_explore"
    use_jumpstart = cfg.method == "transfer_jumpstart_sil"
    has_int = use_rnd or use_rnd_bn or use_re3

    rnd_update_prop = cfg.rnd_slow_update_prop if cfg.method == "transfer_rnd_slow" else 1.0
    rnd = (
        RNDDecaying(
            OBS_DIM,
            coef=cfg.rnd_coef,
            update_epochs=1,
            update_proportion=rnd_update_prop,
            seed=cfg.seed,
        )
        if use_rnd
        else None
    )
    rnd_bn = RNDBatchNorm(OBS_DIM, coef=cfg.rnd_bn_coef, update_epochs=1, seed=cfg.seed) if use_rnd_bn else None
    re3 = EpisodicNovelty(OBS_DIM, num_envs=cfg.num_envs, coef=cfg.re3_coef, seed=cfg.seed) if use_re3 else None
    sil_buf = ContinuousSuccessBuffer(max_transitions=16_384) if use_sil else None
    archive = (
        NovelStateArchive(capacity=cfg.go_explore_capacity, min_obs_dist=cfg.go_explore_min_dist)
        if use_go_explore
        else None
    )

    env = MiniWorkbenchEnv(
        num_envs=cfg.num_envs,
        task_name=cfg.task_name,
        seed=cfg.seed,
        max_steps=cfg.max_episode_steps,
        randomize_layout=cfg.randomize_layout,
    )
    obs_np = env.reset()
    if re3 is not None:
        re3.seed_initial(obs_np)

    N = cfg.num_envs
    T = cfg.rollout_steps
    slot_t = torch.full((N,), COMP_SLOT_IDX, dtype=torch.long)

    buf_obs = torch.zeros((T, N, OBS_DIM))
    buf_next_real = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    buf_act = torch.zeros((T, N, ACT_DIM))
    buf_logp = torch.zeros((T, N))
    buf_prev_noise = torch.zeros((T, N, ACT_DIM))
    buf_has_prev = torch.zeros((T, N), dtype=torch.bool)
    buf_is_policy = torch.ones((T, N), dtype=torch.bool)
    buf_rew_ext = torch.zeros((T, N))
    buf_rew_int = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_v_ext = torch.zeros((T, N))
    buf_v_int = torch.zeros((T, N))

    prev_noise = torch.zeros((N, ACT_DIM))
    has_prev = torch.zeros(N, dtype=torch.bool)
    step_in_ep = np.zeros(N, dtype=np.int32)
    # Track whether each active episode is an unassisted true-start episode so
    # gating and Discovery metrics remain apples-to-apples across all methods.
    is_unassisted_true_start = np.ones(N, dtype=bool)

    guide_steps_left = np.zeros(N, dtype=np.int32)
    guide_chunk_left = np.zeros(N, dtype=np.int32)
    guide_slot = np.zeros(N, dtype=np.int64)
    max_jump_chunks = max(1, env.max_steps // cfg.jumpstart_chunk_steps)

    def _init_jumpstart(env_ids: np.ndarray, jump_prob: float) -> None:
        for i in env_ids:
            idx_i = int(i)
            if rng.random() < jump_prob:
                n_chunks = int(rng.integers(1, max_jump_chunks + 1))
                guide_steps_left[idx_i] = n_chunks * cfg.jumpstart_chunk_steps
                guide_chunk_left[idx_i] = cfg.jumpstart_chunk_steps
                guide_slot[idx_i] = int(rng.integers(0, NUM_SKILLS))
                is_unassisted_true_start[idx_i] = False
            else:
                guide_steps_left[idx_i] = 0
                guide_chunk_left[idx_i] = 0
                is_unassisted_true_start[idx_i] = True

    if use_jumpstart:
        _init_jumpstart(np.arange(N, dtype=np.int32), cfg.jumpstart_prob)

    ep_obs_tr: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_act_tr: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_rew_tr: list[list[float]] = [[] for _ in range(N)]
    recent_outcomes: deque[float] = deque(maxlen=128)

    env_steps = 0
    episodes_done = 0
    train_successes = 0
    first_succ_step: int | None = None
    first_succ_ep: int | None = None
    eval_history: list[EvalPoint] = []
    next_eval_at = 0
    last_intr_mean = 0.0
    last_raw_nov = 0.0
    rho = float(cfg.ar1_rho)
    ar1_scale = float(np.sqrt(max(1e-8, 1.0 - rho * rho)))

    while env_steps < cfg.total_env_steps:
        if env_steps >= next_eval_at:
            sr = evaluate_flat_stage2(
                policy,
                cfg.task_name,
                episodes=cfg.eval_episodes,
                seed=9001,
                randomize_layout=cfg.randomize_layout,
                max_steps=cfg.max_episode_steps,
            )
            eval_history.append(
                EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, last_intr_mean, last_raw_nov)
            )
            next_eval_at += cfg.eval_every_steps

        rolling_sr = float(np.mean(recent_outcomes)) if len(recent_outcomes) >= 16 else 0.0
        sr_gate = float(np.clip(1.0 - rolling_sr / max(cfg.re3_gate_sr, 1e-6), 0.0, 1.0))
        re3_gate = sr_gate if use_re3 else 1.0
        step_snaps: list[EnvStateSnapshot] = []

        for t in range(T):
            obs_t = torch.from_numpy(obs_np)
            with torch.no_grad():
                dist, v_e, v_i = policy(obs_t, slot_t)
                mean = dist.loc
                std = dist.scale
                if rho > 0.0:
                    z = torch.randn_like(mean)
                    noise = torch.where(has_prev.unsqueeze(-1), rho * prev_noise + ar1_scale * std * z, std * z)
                    act_t = mean + noise
                else:
                    act_t = dist.sample()
                    noise = act_t - mean
                logp_t, _ = _ar1_log_prob(mean, std, act_t, prev_noise, has_prev, rho)

                is_pol_np = np.ones(N, dtype=bool)
                if use_jumpstart and guide_policy is not None:
                    guide_mask = guide_steps_left > 0
                    if np.any(guide_mask):
                        g_ids = np.nonzero(guide_mask)[0]
                        g_obs = obs_t[g_ids]
                        g_slots = torch.from_numpy(guide_slot[g_ids])
                        g_act = guide_policy.act_deterministic(g_obs, g_slots)
                        if cfg.jumpstart_noise_std > 0.0:
                            g_act = torch.clamp(g_act + cfg.jumpstart_noise_std * torch.randn_like(g_act), -1.0, 1.0)
                        act_t[g_ids] = g_act
                        noise[g_ids] = 0.0
                        is_pol_np[g_ids] = False

                        guide_steps_left[g_ids] -= 1
                        guide_chunk_left[g_ids] -= 1
                        switch_ids = g_ids[(guide_steps_left[g_ids] > 0) & (guide_chunk_left[g_ids] <= 0)]
                        for si in switch_ids:
                            prev_s = int(guide_slot[si])
                            nxt_s = int(rng.integers(0, NUM_SKILLS - 1))
                            if nxt_s >= prev_s:
                                nxt_s += 1
                            guide_slot[si] = nxt_s
                            guide_chunk_left[si] = cfg.jumpstart_chunk_steps

            buf_obs[t] = obs_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_prev_noise[t] = prev_noise
            buf_has_prev[t] = has_prev
            buf_is_policy[t] = torch.from_numpy(is_pol_np)
            buf_v_ext[t] = v_e
            buf_v_int[t] = v_i

            act_np = act_t.numpy()
            next_obs, rew_ext, done, info = env.step(act_np, auto_reset=False)
            obs_term = next_obs.copy()
            if archive is not None:
                step_snaps.append(env.snapshot_states())
            env_steps += N
            step_in_ep += 1

            buf_next_real[t] = obs_term
            buf_rew_ext[t] = torch.from_numpy(rew_ext)
            buf_done[t] = torch.from_numpy(done.astype(np.float32))

            if re3 is not None:
                # Score RE3 every `re3_stride` ticks (and on episode end) so memory stays compact
                b_ep = np.zeros(N, dtype=np.float32)
                if (t + 1) % cfg.re3_stride == 0 or np.any(done):
                    b_ep = re3.score_step(obs_term, done) * re3_gate
                buf_rew_int[t] = torch.from_numpy(b_ep.astype(np.float32))

            if use_sil and sil_buf is not None:
                succ_flags = info["success"]
                for i in range(N):
                    ep_obs_tr[i].append(obs_np[i].copy())
                    ep_act_tr[i].append(act_np[i].copy())
                    ep_rew_tr[i].append(float(rew_ext[i]))
                    if done[i]:
                        if succ_flags[i]:
                            sil_buf.add_episode(ep_obs_tr[i], ep_act_tr[i], ep_rew_tr[i], cfg.gamma_ext)
                        ep_obs_tr[i].clear()
                        ep_act_tr[i].clear()
                        ep_rew_tr[i].clear()

            # Reset finished envs cleanly after recording true obs_term
            if np.any(done):
                done_ids = np.nonzero(done)[0]
                succ_arr = info["success"]
                for i in done_ids:
                    if is_unassisted_true_start[i]:
                        recent_outcomes.append(1.0 if succ_arr[i] else 0.0)
                episodes_done += int(done.sum())
                unassisted_succ = int((succ_arr & is_unassisted_true_start).sum())
                if unassisted_succ > 0:
                    if first_succ_step is None:
                        first_succ_step = env_steps
                        first_succ_ep = episodes_done
                    train_successes += unassisted_succ

                if archive is not None and archive.size > 0 and sr_gate > 0.0:
                    use_arch = rng.random(done_ids.size) < (cfg.go_explore_prob * sr_gate)
                    arch_ids = done_ids[use_arch]
                    true_ids = done_ids[~use_arch]
                    if true_ids.size > 0:
                        env.reset(true_ids)
                        is_unassisted_true_start[true_ids] = True
                    if arch_ids.size > 0:
                        snaps = archive.sample_snapshots(int(arch_ids.size), rng)
                        env.restore_states(arch_ids, snaps, reset_step_count=True)
                        is_unassisted_true_start[arch_ids] = False
                    next_obs = env.get_obs()
                else:
                    next_obs = env.reset(done_ids)
                    is_unassisted_true_start[done_ids] = True
                    if use_jumpstart:
                        _init_jumpstart(done_ids, cfg.jumpstart_prob * sr_gate)

                if re3 is not None:
                    re3.seed_initial(next_obs[done_ids], env_ids=done_ids)
                step_in_ep[done_ids] = 0

            done_t = torch.from_numpy(done)
            pol_t = torch.from_numpy(is_pol_np)
            reset_ar1 = done_t | (~pol_t)
            prev_noise = torch.where(reset_ar1.unsqueeze(-1), torch.zeros_like(noise), noise)
            has_prev = ~reset_ar1
            obs_np = next_obs

        if rnd is not None:
            b_flat, raw_m = rnd.score_and_update(buf_next_real.reshape(-1, OBS_DIM), train=True)
            buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
            last_intr_mean = float(b_flat.mean())
            last_raw_nov = raw_m
        elif rnd_bn is not None:
            obs_flat = buf_next_real.reshape(-1, OBS_DIM)
            if archive is not None:
                raw_err = rnd_bn.core.raw_error(obs_flat)
                non_done_flat = buf_done.reshape(-1).numpy() < 0.5
                archive.admit_batch(obs_flat, raw_err, non_done_flat, step_snaps, num_envs=N)
            b_flat, raw_m = rnd_bn.score_and_update(obs_flat, train=True)
            if use_rnd_bn_gate:
                b_flat = b_flat * sr_gate
            buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
            last_intr_mean = float(b_flat.mean())
            last_raw_nov = raw_m
        elif re3 is not None:
            last_intr_mean = float(buf_rew_int.mean().item())
            last_raw_nov = last_intr_mean
        else:
            buf_rew_int.zero_()
            last_intr_mean = 0.0
            last_raw_nov = 0.0

        with torch.no_grad():
            _, last_ve, last_vi = policy(torch.from_numpy(obs_np), slot_t)

        adv_e = torch.zeros((T, N))
        adv_i = torch.zeros((T, N))
        gae_e = torch.zeros(N)
        gae_i = torch.zeros(N)
        for t in reversed(range(T)):
            nt = 1.0 - buf_done[t]
            nve = last_ve if t == T - 1 else buf_v_ext[t + 1]
            de = buf_rew_ext[t] + cfg.gamma_ext * nve * nt - buf_v_ext[t]
            gae_e = de + cfg.gamma_ext * cfg.gae_lambda * nt * gae_e
            adv_e[t] = gae_e
            if has_int:
                nti = nt if use_re3 else torch.ones_like(nt)
                nvi = last_vi if t == T - 1 else buf_v_int[t + 1]
                di = buf_rew_int[t] + cfg.gamma_int * nvi * nti - buf_v_int[t]
                gae_i = di + cfg.gamma_int * cfg.gae_lambda * nti * gae_i
                adv_i[t] = gae_i

        ret_e = adv_e + buf_v_ext
        ret_i = adv_i + buf_v_int
        adv_tot = adv_e + adv_i if has_int else adv_e

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_pn = buf_prev_noise.reshape(-1, ACT_DIM)
        b_hp = buf_has_prev.reshape(-1)
        b_is_pol = buf_is_policy.reshape(-1)
        b_adv = adv_tot.reshape(-1)
        b_re = ret_e.reshape(-1)
        b_ri = ret_i.reshape(-1)
        b_slot = torch.full((b_obs.shape[0],), COMP_SLOT_IDX, dtype=torch.long)

        if b_is_pol.any():
            pol_adv = b_adv[b_is_pol]
            adv_std = pol_adv.std()
            if adv_std > 1e-3:
                b_adv = (b_adv - pol_adv.mean()) / (adv_std + 1e-3)
            else:
                b_adv = b_adv - pol_adv.mean()

        n_b = b_obs.shape[0]
        kl_list: list[float] = []
        stop_early = False
        for _ in range(cfg.ppo_epochs):
            if stop_early:
                break
            perm = torch.randperm(n_b)
            for s in range(0, n_b, cfg.minibatch_size):
                mb = perm[s : s + cfg.minibatch_size]
                dist, new_ve, new_vi = policy(b_obs[mb], b_slot[mb])
                vf_loss = 0.5 * ((new_ve - b_re[mb]) ** 2).mean()
                if has_int:
                    vf_loss = vf_loss + 0.5 * ((new_vi - b_ri[mb]) ** 2).mean()

                pol_mask = b_is_pol[mb]
                if pol_mask.any():
                    mb_p = mb[pol_mask]
                    new_logp, ent = _ar1_log_prob(
                        dist.loc[pol_mask],
                        dist.scale[pol_mask],
                        b_act[mb_p],
                        b_pn[mb_p],
                        b_hp[mb_p],
                        rho,
                    )
                    log_ratio = new_logp - b_logp[mb_p]
                    ratio = log_ratio.exp()
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    kl_list.append(approx_kl)
                    if approx_kl > cfg.kl_stop:
                        stop_early = True
                        break
                    surr1 = ratio * b_adv[mb_p]
                    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb_p]
                    pi_loss = -torch.min(surr1, surr2).mean()
                    loss = pi_loss + 0.5 * vf_loss - cfg.ent_coef * ent.mean()
                else:
                    loss = 0.5 * vf_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        # KL-adaptive LR thermostat (keeps AR(1) updates cleanly inside trust region)
        if kl_list:
            mean_kl = float(np.mean(kl_list))
            if mean_kl > 1.5 * cfg.desired_kl:
                lr_now = max(cfg.min_lr, lr_now / 1.3)
            elif mean_kl < 0.5 * cfg.desired_kl:
                lr_now = min(cfg.max_lr, lr_now * 1.2)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

        # Self-Imitation Learning (gated off once rolling SR >= sil_gate_sr;
        # detach log_std so early single-demo SIL never collapses exploration std).
        if sil_buf is not None and sil_buf.size >= 32 and rolling_sr < cfg.sil_gate_sr:
            for _ in range(cfg.sil_updates_per_iter):
                s_obs, s_act, s_ret = sil_buf.sample(cfg.sil_batch_size, rng)
                s_slot = torch.full((s_obs.shape[0],), COMP_SLOT_IDX, dtype=torch.long)
                dist, v_e, _ = policy(s_obs, s_slot)
                adv_pos = torch.clamp(s_ret - v_e.detach(), min=0.0)
                dist_sil = Normal(dist.loc, dist.scale.detach())
                logp_s = dist_sil.log_prob(s_act).sum(dim=-1)
                sil_pi = -(logp_s * adv_pos).mean()
                sil_vf = 0.5 * (torch.clamp(s_ret - v_e, min=0.0) ** 2).mean()
                sil_loss = cfg.sil_coef * (sil_pi + 0.5 * sil_vf)
                optimizer.zero_grad()
                sil_loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

    sr = evaluate_flat_stage2(
        policy,
        cfg.task_name,
        episodes=cfg.eval_episodes,
        seed=9001,
        randomize_layout=cfg.randomize_layout,
        max_steps=cfg.max_episode_steps,
    )
    eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, last_intr_mean, last_raw_nov))
    summary = summarize_run(
        task=cfg.task_name,
        method=cfg.method,
        seed=cfg.seed,
        total_env_steps=env_steps,
        first_success_step=first_succ_step,
        first_success_episode=first_succ_ep,
        total_train_successes=train_successes,
        eval_history=eval_history,
    )
    return summary, eval_history


def _run_one_flat(args: tuple[FlatStage2Config, str]) -> dict[str, object]:
    cfg, ckpt = args
    t0 = time.perf_counter()
    summary, hist = run_flat_stage2(cfg, stage1_ckpt=ckpt)
    return {
        "summary": summary.to_dict(),
        "history": [asdict(pt) for pt in hist],
        "elapsed_sec": time.perf_counter() - t0,
    }


def run_flat_benchmark(
    tasks: list[str],
    methods: list[str],
    seeds: list[int],
    stage1_ckpt: str,
    out_dir: str | Path,
    total_env_steps: int = 2_000_000,
    eval_every_steps: int = 80_000,
    randomize_layout: bool = False,
    ar1_rho: float = 0.70,
    workers: int = 10,
) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            FlatStage2Config(
                task_name=task,
                method=method,
                seed=seed,
                randomize_layout=randomize_layout,
                total_env_steps=total_env_steps,
                eval_every_steps=eval_every_steps,
                ar1_rho=ar1_rho,
            ),
            stage1_ckpt,
        )
        for task in tasks
        for method in methods
        for seed in seeds
    ]
    t0 = time.perf_counter()
    results: list[dict[str, object]] = []
    print(f"Launching {len(jobs)} flat end-to-end continuous runs across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one_flat, j): j[0] for j in jobs}
        done_n = 0
        for fut in as_completed(futs):
            cfg = futs[fut]
            res = fut.result()
            results.append(res)
            done_n += 1
            s = res["summary"]
            print(
                f"  [{done_n:3d}/{len(jobs)}] {cfg.task_name:22s} {cfg.method:18s} s={cfg.seed} "
                f"disc={str(s['discovered']):5s} 1st={s['steps_to_first_success']:9.0f} "
                f"conv80={str(s['converted_80']):5s} peak={s['peak_eval_success']:.2f} "
                f"last3={s['last3_eval_success']:.2f} coll={str(s['collapsed']):5s} ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )
    results.sort(key=lambda r: (r["summary"]["task"], methods.index(r["summary"]["method"]), r["summary"]["seed"]))
    payload = {
        "mode": "flat_continuous_onehot",
        "tasks": tasks,
        "methods": methods,
        "seeds": seeds,
        "stage1_ckpt": stage1_ckpt,
        "randomize_layout": randomize_layout,
        "ar1_rho": ar1_rho,
        "total_env_steps": total_env_steps,
        "eval_every_steps": eval_every_steps,
        "elapsed_sec": time.perf_counter() - t0,
        "runs": results,
    }
    raw_path = out / "flat_benchmark_results.json"
    raw_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(results)} flat runs to {raw_path} in {payload['elapsed_sec']:.1f}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Flat end-to-end continuous one-hot transfer CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="Train Stage 1 flat 9-slot continuous policy.")
    p1.add_argument("--out", type=str, default="outputs/mini_workbench/flat_stage1")
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--updates", type=int, default=700)
    p1.add_argument("--hidden", type=int, default=128)
    p1.add_argument("--randomize-layout", action="store_true")

    p2 = sub.add_parser("stage2", help="Run multi-seed flat continuous Stage 2 benchmark.")
    p2.add_argument("--stage1-ckpt", type=str, default="outputs/mini_workbench/flat_stage1/flat_stage1.pt")
    p2.add_argument("--out", type=str, default="outputs/mini_workbench/flat_stage2")
    p2.add_argument("--tasks", nargs="+", default=["open_and_flip", "unlock_open_flip"])
    p2.add_argument("--methods", nargs="+", default=list(FLAT_METHODS))
    p2.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p2.add_argument("--steps", type=int, default=2_000_000)
    p2.add_argument("--eval-every", type=int, default=80_000)
    p2.add_argument("--ar1-rho", type=float, default=0.70)
    p2.add_argument("--randomize-layout", action="store_true")
    p2.add_argument("--workers", type=int, default=10)

    args = parser.parse_args()
    if args.cmd == "stage1":
        cfg = FlatStage1Config(
            seed=args.seed,
            num_updates=args.updates,
            hidden=args.hidden,
            randomize_layout=args.randomize_layout,
        )
        print(json.dumps(train_flat_stage1(cfg, args.out), indent=2))
    else:
        run_flat_benchmark(
            tasks=args.tasks,
            methods=args.methods,
            seeds=args.seeds,
            stage1_ckpt=args.stage1_ckpt,
            out_dir=args.out,
            total_env_steps=args.steps,
            eval_every_steps=args.eval_every,
            randomize_layout=args.randomize_layout,
            ar1_rho=args.ar1_rho,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
