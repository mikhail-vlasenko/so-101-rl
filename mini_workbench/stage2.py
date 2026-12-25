"""Stage 2: Sparse compositional transfer runners and comparison algorithms.

Implements:
- ``SkillMacroEnv``: executes a Stage 1 continuous ``AtomicSkillPolicy`` in
  16-tick macro-steps on unseen sparse compositional tasks (terminal reward only).
- From-scratch continuous control baseline: ``scratch_ppo``.
- On-policy PPO transfer family: ``ppo``, ``ppo_rnd``, ``ppo_rnd_batchnorm``,
  ``ppo_episodic``, ``ppo_sil``, ``ppo_rnd_sil``.
- Off-policy Discrete-SAC transfer family: ``sac``, ``sac_rnd``.

Every run reports progress against exact continuous environment steps and
produces a ``BottleneckSummary`` separating Discovery, Credit Assignment,
and Retention.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from mini_workbench.atomic import AtomicSkillPolicy, load_atomic_policy
from mini_workbench.curiosity import EpisodicNovelty, NovelDDecaying, RNDBatchNorm, RNDDecaying
from mini_workbench.env import (
    ACT_DIM,
    NUM_SKILLS,
    OBS_DIM,
    SKILL_TO_IDX,
    MiniWorkbenchEnv,
)
from mini_workbench.metrics import BottleneckSummary, EvalPoint, summarize_run


TASK_DISTRACTOR_IDS: dict[str, tuple[int, ...]] = {
    "open_and_flip": (
        SKILL_TO_IDX["toggle_button_c"],
        SKILL_TO_IDX["slide_bar"],
        SKILL_TO_IDX["flip_switch_a"],
        SKILL_TO_IDX["pick_block"],
        SKILL_TO_IDX["place_in_tray"],
        SKILL_TO_IDX["close_drawer"],
    ),
    "unlock_open_flip": (
        SKILL_TO_IDX["toggle_button_c"],
        SKILL_TO_IDX["slide_bar"],
        SKILL_TO_IDX["pick_block"],
        SKILL_TO_IDX["place_in_tray"],
        SKILL_TO_IDX["close_drawer"],
    ),
    "unlock_open_pick_place": (
        SKILL_TO_IDX["toggle_button_c"],
        SKILL_TO_IDX["slide_bar"],
        SKILL_TO_IDX["flip_switch_b"],
        SKILL_TO_IDX["close_drawer"],
    ),
    "double_lock_pick_place": (
        SKILL_TO_IDX["toggle_button_c"],
        SKILL_TO_IDX["flip_switch_b"],
        SKILL_TO_IDX["close_drawer"],
    ),
}

ALL_METHODS: tuple[str, ...] = (
    "scratch_ppo",
    "ppo",
    "ppo_rnd_batchnorm",
    "ppo_rnd",
    "ppo_episodic",
    "ppo_episodic_gated",
    "ppo_noveld",
    "ppo_sil",
    "ppo_rnd_sil",
    "sac",
    "sac_rnd",
    "sac_rnd_suc",
)


def _ortho(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class SkillMacroEnv:
    """Runs a Stage 1 continuous skill policy inside MiniWorkbenchEnv."""

    def __init__(
        self,
        env: MiniWorkbenchEnv,
        atomic_policy: AtomicSkillPolicy,
        macro_steps: int = 16,
    ) -> None:
        self.env = env
        self.atomic_policy = atomic_policy
        self.macro_steps = int(macro_steps)
        self.num_envs = env.num_envs

    def reset(self) -> np.ndarray:
        return self.env.reset()

    @torch.no_grad()
    def step(
        self, skill_ids: np.ndarray, auto_reset: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | int]]:
        """Execute chosen skills for up to ``macro_steps`` continuous ticks.

        Returns ``(obs_next, obs_terminal, reward, done, info)`` where
        ``obs_terminal`` preserves the true terminal state before reset (for
        curiosity scoring and off-policy targets) and ``obs_next`` is the
        post-reset observation ready for the next policy call.
        """
        skill_t = torch.as_tensor(skill_ids, dtype=torch.long)
        done_any = np.zeros(self.num_envs, dtype=bool)
        success_any = np.zeros(self.num_envs, dtype=bool)
        rew_acc = np.zeros(self.num_envs, dtype=np.float32)
        obs_terminal = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        ticks_total = 0

        obs = self.env.get_obs()
        for _ in range(self.macro_steps):
            active = ~done_any
            if not np.any(active):
                break
            ticks_total += int(active.sum())
            act = self.atomic_policy.act_deterministic(torch.from_numpy(obs), skill_t).numpy()
            # Zero out actions on already-finished envs (their state is frozen until reset)
            if not np.all(active):
                act[~active] = 0.0
            next_obs, rew, done, info = self.env.step(act, auto_reset=False)
            newly_done = active & done
            rew_acc[active] += rew[active]
            success_any |= active & info["success"]
            if np.any(newly_done):
                obs_terminal[newly_done] = next_obs[newly_done]
            done_any |= newly_done
            obs = next_obs

        still_alive = ~done_any
        if np.any(still_alive):
            obs_terminal[still_alive] = obs[still_alive]

        if auto_reset and np.any(done_any):
            obs_next = self.env.reset(np.nonzero(done_any)[0])
        else:
            obs_next = obs

        out_info: dict[str, np.ndarray | int] = {
            "success": success_any,
            "ticks": ticks_total,
        }
        return obs_next, obs_terminal, rew_acc, done_any, out_info


class SkillActorCritic(nn.Module):
    """Discrete policy over Stage 1 skills with separate extrinsic & intrinsic critics."""

    def __init__(self, obs_dim: int = OBS_DIM, num_skills: int = NUM_SKILLS, hidden: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, num_skills), 0.01),
        )
        self.v_ext = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )
        self.v_int = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        return Categorical(logits=logits), self.v_ext(obs).squeeze(-1), self.v_int(obs).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).argmax(dim=-1)


class FlatContinuousActorCritic(nn.Module):
    """From-scratch continuous actor-critic (no Stage 1 atomic prior)."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, act_dim), 0.01),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.2))
        self.critic = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), 1.0),
        )

    def dist_and_value(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = self.log_std.clamp(-2.0, 0.5).exp().expand_as(mean)
        return Normal(mean, std), self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))


class SuccessEpisodeBuffer:
    """Stores successful trajectories for Self-Imitation Learning (SIL)."""

    def __init__(self, max_transitions: int = 4096) -> None:
        self.max_transitions = max_transitions
        self.obs = np.zeros((max_transitions, OBS_DIM), dtype=np.float32)
        self.act = np.zeros(max_transitions, dtype=np.int64)
        self.ret = np.zeros(max_transitions, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_episode(self, ep_obs: list[np.ndarray], ep_act: list[int], ep_rew: list[float], gamma: float) -> None:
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


class DiscreteSAC(nn.Module):
    """Off-policy Discrete Soft Actor-Critic over Stage 1 atomic skills."""

    def __init__(self, obs_dim: int = OBS_DIM, num_skills: int = NUM_SKILLS, hidden: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, num_skills), 0.01),
        )
        self.q1 = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, num_skills), 0.1),
        )
        self.q2 = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, num_skills), 0.1),
        )

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).argmax(dim=-1)

    @torch.no_grad()
    def act_sample(self, obs: torch.Tensor) -> torch.Tensor:
        return Categorical(logits=self.actor(obs)).sample()


class ReplayBuffer:
    """Off-policy macro-step transition buffer storing extrinsic reward separately."""

    def __init__(self, capacity: int = 60_000) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew_ext = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew_ext: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
    ) -> None:
        b = obs.shape[0]
        if self.ptr + b <= self.capacity:
            sl = slice(self.ptr, self.ptr + b)
            self.obs[sl] = obs
            self.act[sl] = act
            self.rew_ext[sl] = rew_ext
            self.next_obs[sl] = next_obs
            self.done[sl] = done
            self.ptr = (self.ptr + b) % self.capacity
        else:
            first = self.capacity - self.ptr
            self.obs[self.ptr :] = obs[:first]
            self.act[self.ptr :] = act[:first]
            self.rew_ext[self.ptr :] = rew_ext[:first]
            self.next_obs[self.ptr :] = next_obs[:first]
            self.done[self.ptr :] = done[:first]
            rem = b - first
            self.obs[:rem] = obs[first:]
            self.act[:rem] = act[first:]
            self.rew_ext[:rem] = rew_ext[first:]
            self.next_obs[:rem] = next_obs[first:]
            self.done[:rem] = done[first:]
            self.ptr = rem
        self.size = min(self.size + b, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.act[idx],
            self.rew_ext[idx],
            self.next_obs[idx],
            self.done[idx],
        )


@dataclass(frozen=True)
class Stage2Config:
    task_name: str
    method: str
    seed: int = 0
    randomize_layout: bool = False
    total_env_steps: int = 600_000
    eval_every_steps: int = 24_000
    eval_episodes: int = 64
    num_envs: int = 32
    macro_steps: int = 16
    # PPO settings
    ppo_rollout_macro: int = 16
    ppo_lr: float = 1.5e-3
    ppo_gamma_ext: float = 0.96
    ppo_gamma_int: float = 0.90
    ppo_gae_lambda: float = 0.95
    ppo_clip_eps: float = 0.2
    ppo_ent_coef: float = 0.02
    ppo_epochs: int = 4
    ppo_minibatch: int = 128
    # Curiosity settings
    rnd_coef: float = 0.15
    rnd_bn_coef: float = 0.15
    episodic_coef: float = 0.10
    noveld_coef: float = 0.25
    episodic_gate_sr: float = 0.50
    # SIL settings
    sil_updates_per_iter: int = 4
    sil_batch_size: int = 128
    sil_coef: float = 1.0
    sil_vf_coef: float = 0.5
    # SAC settings
    sac_lr: float = 1.0e-3
    sac_gamma: float = 0.96
    sac_tau: float = 0.015
    sac_batch_size: int = 256
    sac_target_entropy_ratio: float = 0.30
    sac_alpha_min: float = 0.015
    sac_alpha_max: float = 0.08
    sac_updates_per_macro: int = 4
    sac_suc_frac: float = 0.25


@torch.no_grad()
def evaluate_skill_policy(
    policy: SkillActorCritic | DiscreteSAC,
    atomic_policy: AtomicSkillPolicy,
    task_name: str,
    episodes: int = 64,
    macro_steps: int = 16,
    seed: int = 9001,
    randomize_layout: bool = False,
) -> tuple[float, float]:
    """Evaluate deterministic skill-transfer policy; returns (success_rate, distractor_rate)."""
    env = MiniWorkbenchEnv(
        num_envs=episodes,
        task_name=task_name,
        seed=seed,
        randomize_layout=randomize_layout,
    )
    macro_env = SkillMacroEnv(env, atomic_policy, macro_steps=macro_steps)
    obs = macro_env.reset()
    solved = np.zeros(episodes, dtype=bool)
    active = np.ones(episodes, dtype=bool)
    dist_choices = 0
    total_choices = 0
    max_macros = (env.max_steps + macro_steps - 1) // macro_steps
    dist_ids = TASK_DISTRACTOR_IDS[task_name]
    for _ in range(max_macros):
        if not np.any(active):
            break
        skills = policy.act_greedy(torch.from_numpy(obs)).numpy()
        active_skills = skills[active]
        total_choices += int(active_skills.size)
        dist_choices += int(np.isin(active_skills, dist_ids).sum())
        obs, _, _, done, info = macro_env.step(skills, auto_reset=False)
        solved |= active & np.asarray(info["success"], dtype=bool)
        active &= ~done
    return float(solved.mean()), float(dist_choices / max(1, total_choices))


@torch.no_grad()
def evaluate_flat_policy(
    policy: FlatContinuousActorCritic,
    task_name: str,
    episodes: int = 64,
    seed: int = 9001,
    randomize_layout: bool = False,
) -> float:
    """Evaluate deterministic from-scratch continuous policy."""
    env = MiniWorkbenchEnv(
        num_envs=episodes,
        task_name=task_name,
        seed=seed,
        randomize_layout=randomize_layout,
    )
    obs = env.reset()
    solved = np.zeros(episodes, dtype=bool)
    active = np.ones(episodes, dtype=bool)
    for _ in range(env.max_steps):
        if not np.any(active):
            break
        act = policy.act_greedy(torch.from_numpy(obs)).numpy()
        obs, _, done, info = env.step(act, auto_reset=False)
        solved |= active & info["success"]
        active &= ~done
    return float(solved.mean())


def _run_scratch_ppo(cfg: Stage2Config) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """From-scratch continuous PPO control (no Stage 1 atomic prior)."""
    env = MiniWorkbenchEnv(
        num_envs=cfg.num_envs,
        task_name=cfg.task_name,
        seed=cfg.seed,
        randomize_layout=cfg.randomize_layout,
    )
    policy = FlatContinuousActorCritic()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset()
    rollout_len = 64
    env_steps = 0
    episodes_done = 0
    train_successes = 0
    first_succ_step: int | None = None
    first_succ_ep: int | None = None
    eval_history: list[EvalPoint] = []
    next_eval_at = 0

    buf_obs = torch.zeros((rollout_len, cfg.num_envs, OBS_DIM))
    buf_act = torch.zeros((rollout_len, cfg.num_envs, ACT_DIM))
    buf_logp = torch.zeros((rollout_len, cfg.num_envs))
    buf_rew = torch.zeros((rollout_len, cfg.num_envs))
    buf_done = torch.zeros((rollout_len, cfg.num_envs))
    buf_val = torch.zeros((rollout_len, cfg.num_envs))

    while env_steps < cfg.total_env_steps:
        if env_steps >= next_eval_at:
            sr = evaluate_flat_policy(
                policy,
                cfg.task_name,
                episodes=cfg.eval_episodes,
                seed=9001,
                randomize_layout=cfg.randomize_layout,
            )
            eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, 0.0, 0.0))
            next_eval_at += cfg.eval_every_steps

        for t in range(rollout_len):
            obs_t = torch.from_numpy(obs_np)
            with torch.no_grad():
                dist, val = policy.dist_and_value(obs_t)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
            buf_obs[t] = obs_t
            buf_act[t] = act
            buf_logp[t] = logp
            buf_val[t] = val

            obs_np, rew, done, info = env.step(act.numpy(), auto_reset=True)
            env_steps += cfg.num_envs
            buf_rew[t] = torch.from_numpy(rew)
            buf_done[t] = torch.from_numpy(done.astype(np.float32))
            if np.any(done):
                episodes_done += int(done.sum())
                succ_n = int(info["success"].sum())
                if succ_n > 0:
                    if first_succ_step is None:
                        first_succ_step = env_steps
                        first_succ_ep = episodes_done
                    train_successes += succ_n

        with torch.no_grad():
            _, last_val = policy.dist_and_value(torch.from_numpy(obs_np))

        adv = torch.zeros_like(buf_rew)
        gae = torch.zeros(cfg.num_envs)
        for t in reversed(range(rollout_len)):
            nt = 1.0 - buf_done[t]
            nv = last_val if t == rollout_len - 1 else buf_val[t + 1]
            delta = buf_rew[t] + 0.99 * nv * nt - buf_val[t]
            gae = delta + 0.99 * 0.95 * nt * gae
            adv[t] = gae
        ret = adv + buf_val

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        std = b_adv.std()
        if std > 1e-6:
            b_adv = (b_adv - b_adv.mean()) / (std + 1e-8)

        n_b = b_obs.shape[0]
        for _ in range(4):
            perm = torch.randperm(n_b)
            for s in range(0, n_b, 256):
                mb = perm[s : s + 256]
                dist, new_val = policy.dist_and_value(b_obs[mb])
                new_logp = dist.log_prob(b_act[mb]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1)
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(0.8, 1.2) * b_adv[mb]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((new_val - b_ret[mb]) ** 2).mean() - 0.01 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

    # Final eval
    sr = evaluate_flat_policy(
        policy,
        cfg.task_name,
        episodes=cfg.eval_episodes,
        seed=9001,
        randomize_layout=cfg.randomize_layout,
    )
    eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, 0.0, 0.0))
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


def _run_ppo_transfer(
    cfg: Stage2Config, atomic_policy: AtomicSkillPolicy
) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """Run on-policy PPO transfer variants (plain, RND, RND-BN, Episodic, Gated-RE3, NovelD, SIL, RND+SIL)."""
    env = MiniWorkbenchEnv(
        num_envs=cfg.num_envs,
        task_name=cfg.task_name,
        seed=cfg.seed,
        randomize_layout=cfg.randomize_layout,
    )
    macro_env = SkillMacroEnv(env, atomic_policy, macro_steps=cfg.macro_steps)
    policy = SkillActorCritic()
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.ppo_lr, eps=1e-5)

    use_rnd = cfg.method in ("ppo_rnd", "ppo_rnd_sil")
    use_rnd_bn = cfg.method == "ppo_rnd_batchnorm"
    use_episodic = cfg.method in ("ppo_episodic", "ppo_episodic_gated")
    use_ep_gate = cfg.method == "ppo_episodic_gated"
    use_noveld = cfg.method == "ppo_noveld"
    use_sil = cfg.method in ("ppo_sil", "ppo_rnd_sil")

    rnd = RNDDecaying(OBS_DIM, coef=cfg.rnd_coef, seed=cfg.seed) if use_rnd else None
    rnd_bn = RNDBatchNorm(OBS_DIM, coef=cfg.rnd_bn_coef, seed=cfg.seed) if use_rnd_bn else None
    episodic = EpisodicNovelty(OBS_DIM, num_envs=cfg.num_envs, coef=cfg.episodic_coef, seed=cfg.seed) if use_episodic else None
    noveld = NovelDDecaying(OBS_DIM, num_envs=cfg.num_envs, coef=cfg.noveld_coef, seed=cfg.seed) if use_noveld else None
    sil_buf = SuccessEpisodeBuffer(max_transitions=4096) if use_sil else None
    recent_outcomes: deque[float] = deque(maxlen=64)

    obs_np = macro_env.reset()
    if episodic is not None:
        episodic.seed_initial(obs_np)
    if noveld is not None:
        noveld.seed_initial(obs_np)

    # Per-env active episode traces for SIL
    ep_obs_traces: list[list[np.ndarray]] = [[] for _ in range(cfg.num_envs)]
    ep_act_traces: list[list[int]] = [[] for _ in range(cfg.num_envs)]
    ep_rew_traces: list[list[float]] = [[] for _ in range(cfg.num_envs)]

    rng = np.random.default_rng(cfg.seed + 55_555)
    T = cfg.ppo_rollout_macro
    N = cfg.num_envs

    buf_obs = torch.zeros((T, N, OBS_DIM))
    buf_next_real = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    buf_ep_w = np.zeros((T, N), dtype=np.float32)
    buf_act = torch.zeros((T, N), dtype=torch.long)
    buf_logp = torch.zeros((T, N))
    buf_rew_ext = torch.zeros((T, N))
    buf_rew_int = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_v_ext = torch.zeros((T, N))
    buf_v_int = torch.zeros((T, N))

    env_steps = 0
    episodes_done = 0
    train_successes = 0
    first_succ_step: int | None = None
    first_succ_ep: int | None = None
    eval_history: list[EvalPoint] = []
    next_eval_at = 0
    last_intr_mean = 0.0
    last_raw_nov = 0.0

    while env_steps < cfg.total_env_steps:
        if env_steps >= next_eval_at:
            sr, dr = evaluate_skill_policy(
                policy,
                atomic_policy,
                cfg.task_name,
                episodes=cfg.eval_episodes,
                macro_steps=cfg.macro_steps,
                seed=9001,
                randomize_layout=cfg.randomize_layout,
            )
            eval_history.append(
                EvalPoint(env_steps, episodes_done, train_successes, sr, dr, last_intr_mean, last_raw_nov)
            )
            next_eval_at += cfg.eval_every_steps

        ep_gate = 1.0
        if use_ep_gate and len(recent_outcomes) >= 16:
            rolling_sr = float(np.mean(recent_outcomes))
            ep_gate = float(np.clip(1.0 - rolling_sr / max(cfg.episodic_gate_sr, 1e-6), 0.0, 1.0))

        for t in range(T):
            obs_t = torch.from_numpy(obs_np)
            with torch.no_grad():
                dist, v_ext, v_int = policy(obs_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t)
            buf_obs[t] = obs_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_v_ext[t] = v_ext
            buf_v_int[t] = v_int

            act_np = act_t.numpy()
            next_obs, obs_term, rew_ext, done, info = macro_env.step(act_np, auto_reset=True)
            env_steps += int(info["ticks"])

            buf_next_real[t] = obs_term
            buf_rew_ext[t] = torch.from_numpy(rew_ext)
            buf_done[t] = torch.from_numpy(done.astype(np.float32))

            if episodic is not None:
                b_ep = episodic.score_step(obs_term, done) * ep_gate
                buf_rew_int[t] = torch.from_numpy(b_ep.astype(np.float32))
                if np.any(done):
                    done_ids = np.nonzero(done)[0]
                    episodic.seed_initial(next_obs[done_ids], env_ids=done_ids)
            elif noveld is not None:
                buf_ep_w[t] = noveld.episodic_step(obs_term, done)
                if np.any(done):
                    done_ids = np.nonzero(done)[0]
                    noveld.seed_initial(next_obs[done_ids], env_ids=done_ids)

            if use_sil and sil_buf is not None:
                succ_flags = np.asarray(info["success"], dtype=bool)
                for i in range(N):
                    ep_obs_traces[i].append(obs_np[i].copy())
                    ep_act_traces[i].append(int(act_np[i]))
                    ep_rew_traces[i].append(float(rew_ext[i]))
                    if done[i]:
                        if succ_flags[i]:
                            sil_buf.add_episode(ep_obs_traces[i], ep_act_traces[i], ep_rew_traces[i], cfg.ppo_gamma_ext)
                        ep_obs_traces[i].clear()
                        ep_act_traces[i].clear()
                        ep_rew_traces[i].clear()

            if np.any(done):
                done_ids = np.nonzero(done)[0]
                succ_arr = np.asarray(info["success"], dtype=bool)
                for i in done_ids:
                    recent_outcomes.append(1.0 if succ_arr[i] else 0.0)
                episodes_done += int(done.sum())
                succ_n = int(succ_arr.sum())
                if succ_n > 0:
                    if first_succ_step is None:
                        first_succ_step = env_steps
                        first_succ_ep = episodes_done
                    train_successes += succ_n

            obs_np = next_obs

        # Compute batch RND / NovelD bonuses on true next states
        if rnd is not None:
            flat_next = buf_next_real.reshape(-1, OBS_DIM)
            b_flat, raw_m = rnd.score_and_update(flat_next, train=True)
            buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
            last_intr_mean = float(b_flat.mean())
            last_raw_nov = raw_m
        elif rnd_bn is not None:
            flat_next = buf_next_real.reshape(-1, OBS_DIM)
            b_flat, raw_m = rnd_bn.score_and_update(flat_next, train=True)
            buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
            last_intr_mean = float(b_flat.mean())
            last_raw_nov = raw_m
        elif noveld is not None:
            flat_prev = buf_obs.numpy().reshape(-1, OBS_DIM)
            flat_next = buf_next_real.reshape(-1, OBS_DIM)
            flat_ep = buf_ep_w.reshape(-1)
            b_flat, raw_m = noveld.score_batch_and_update(flat_prev, flat_next, flat_ep, train=True)
            buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
            last_intr_mean = float(b_flat.mean())
            last_raw_nov = raw_m
        elif episodic is not None:
            last_intr_mean = float(buf_rew_int.mean().item())
            last_raw_nov = last_intr_mean
        else:
            buf_rew_int.zero_()
            last_intr_mean = 0.0
            last_raw_nov = 0.0

        with torch.no_grad():
            _, last_v_ext, last_v_int = policy(torch.from_numpy(obs_np))

        # Dual-head GAE: extrinsic (episodic) + intrinsic (episodic for RE3/NovelD, non-episodic for RND)
        adv_ext = torch.zeros((T, N))
        adv_int = torch.zeros((T, N))
        gae_e = torch.zeros(N)
        gae_i = torch.zeros(N)
        has_int = use_rnd or use_rnd_bn or use_episodic or use_noveld
        for t in reversed(range(T)):
            nt = 1.0 - buf_done[t]
            nv_e = last_v_ext if t == T - 1 else buf_v_ext[t + 1]
            delta_e = buf_rew_ext[t] + cfg.ppo_gamma_ext * nv_e * nt - buf_v_ext[t]
            gae_e = delta_e + cfg.ppo_gamma_ext * cfg.ppo_gae_lambda * nt * gae_e
            adv_ext[t] = gae_e

            if has_int:
                nt_i = nt if (use_episodic or use_noveld) else torch.ones_like(nt)
                nv_i = last_v_int if t == T - 1 else buf_v_int[t + 1]
                delta_i = buf_rew_int[t] + cfg.ppo_gamma_int * nv_i * nt_i - buf_v_int[t]
                gae_i = delta_i + cfg.ppo_gamma_int * cfg.ppo_gae_lambda * nt_i * gae_i
                adv_int[t] = gae_i

        ret_ext = adv_ext + buf_v_ext
        ret_int = adv_int + buf_v_int
        adv_tot = adv_ext + adv_int if has_int else adv_ext

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_act = buf_act.reshape(-1)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv_tot.reshape(-1)
        b_ret_e = ret_ext.reshape(-1)
        b_ret_i = ret_int.reshape(-1)

        adv_std = b_adv.std()
        if adv_std > 1e-3:
            b_adv = (b_adv - b_adv.mean()) / (adv_std + 1e-3)
        else:
            b_adv = b_adv - b_adv.mean()

        n_b = b_obs.shape[0]
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n_b)
            for s in range(0, n_b, cfg.ppo_minibatch):
                mb = perm[s : s + cfg.ppo_minibatch]
                dist, new_ve, new_vi = policy(b_obs[mb])
                new_logp = dist.log_prob(b_act[mb])
                ent = dist.entropy()
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1.0 - cfg.ppo_clip_eps, 1.0 + cfg.ppo_clip_eps) * b_adv[mb]
                pi_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((new_ve - b_ret_e[mb]) ** 2).mean()
                if has_int:
                    vf_loss = vf_loss + 0.5 * ((new_vi - b_ret_i[mb]) ** 2).mean()
                loss = pi_loss + 0.5 * vf_loss - cfg.ppo_ent_coef * ent.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        # Self-Imitation Learning (Success Replay) updates on stored successful episodes
        if sil_buf is not None and sil_buf.size > 0:
            for _ in range(cfg.sil_updates_per_iter):
                s_obs, s_act, s_ret = sil_buf.sample(cfg.sil_batch_size, rng)
                dist, v_e, _ = policy(s_obs)
                adv_pos = torch.clamp(s_ret - v_e.detach(), min=0.0)
                logp_s = dist.log_prob(s_act)
                sil_pi = -(logp_s * adv_pos).mean()
                sil_vf = 0.5 * (torch.clamp(s_ret - v_e, min=0.0) ** 2).mean()
                sil_loss = cfg.sil_coef * (sil_pi + cfg.sil_vf_coef * sil_vf)
                optimizer.zero_grad()
                sil_loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

    sr, dr = evaluate_skill_policy(
        policy,
        atomic_policy,
        cfg.task_name,
        episodes=cfg.eval_episodes,
        macro_steps=cfg.macro_steps,
        seed=9001,
        randomize_layout=cfg.randomize_layout,
    )
    eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, dr, last_intr_mean, last_raw_nov))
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


def _run_sac_transfer(
    cfg: Stage2Config, atomic_policy: AtomicSkillPolicy
) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """Run Off-Policy Discrete SAC transfer (with optional fresh decaying RND)."""
    env = MiniWorkbenchEnv(
        num_envs=cfg.num_envs,
        task_name=cfg.task_name,
        seed=cfg.seed,
        randomize_layout=cfg.randomize_layout,
    )
    macro_env = SkillMacroEnv(env, atomic_policy, macro_steps=cfg.macro_steps)

    agent = DiscreteSAC()
    q1_targ = nn.Sequential(
        nn.Linear(OBS_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, NUM_SKILLS)
    )
    q2_targ = nn.Sequential(
        nn.Linear(OBS_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, NUM_SKILLS)
    )
    q1_targ.load_state_dict(agent.q1.state_dict())
    q2_targ.load_state_dict(agent.q2.state_dict())
    for p in list(q1_targ.parameters()) + list(q2_targ.parameters()):
        p.requires_grad_(False)

    actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=cfg.sac_lr)
    q_opt = torch.optim.Adam(list(agent.q1.parameters()) + list(agent.q2.parameters()), lr=cfg.sac_lr)
    target_entropy = cfg.sac_target_entropy_ratio * float(np.log(NUM_SKILLS))
    log_alpha = torch.tensor(np.log(min(0.08, cfg.sac_alpha_max)), dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.sac_lr)

    use_rnd = cfg.method in ("sac_rnd", "sac_rnd_suc")
    use_suc_replay = cfg.method == "sac_rnd_suc"
    rnd = RNDDecaying(OBS_DIM, coef=cfg.rnd_coef, update_epochs=1, seed=cfg.seed) if use_rnd else None
    replay = ReplayBuffer(capacity=60_000)
    suc_replay = ReplayBuffer(capacity=8_000) if use_suc_replay else None
    ep_traces: list[list[tuple[np.ndarray, int, float, np.ndarray, float]]] = [[] for _ in range(cfg.num_envs)]
    rng = np.random.default_rng(cfg.seed + 77_777)

    obs_np = macro_env.reset()
    env_steps = 0
    episodes_done = 0
    train_successes = 0
    first_succ_step: int | None = None
    first_succ_ep: int | None = None
    eval_history: list[EvalPoint] = []
    next_eval_at = 0
    last_intr_mean = 0.0
    last_raw_nov = 0.0
    rnd_fit_buf: list[np.ndarray] = []

    while env_steps < cfg.total_env_steps:
        if env_steps >= next_eval_at:
            sr, dr = evaluate_skill_policy(
                agent,
                atomic_policy,
                cfg.task_name,
                episodes=cfg.eval_episodes,
                macro_steps=cfg.macro_steps,
                seed=9001,
                randomize_layout=cfg.randomize_layout,
            )
            eval_history.append(
                EvalPoint(env_steps, episodes_done, train_successes, sr, dr, last_intr_mean, last_raw_nov)
            )
            next_eval_at += cfg.eval_every_steps

        if replay.size < 512:
            act_np = rng.integers(0, NUM_SKILLS, size=cfg.num_envs)
        else:
            act_np = agent.act_sample(torch.from_numpy(obs_np)).numpy()

        next_obs, obs_term, rew_ext, done, info = macro_env.step(act_np, auto_reset=True)
        env_steps += int(info["ticks"])
        done_f = done.astype(np.float32)
        replay.add_batch(obs_np, act_np, rew_ext, obs_term, done_f)

        if suc_replay is not None:
            succ_flags = np.asarray(info["success"], dtype=bool)
            for i in range(cfg.num_envs):
                ep_traces[i].append((obs_np[i].copy(), int(act_np[i]), float(rew_ext[i]), obs_term[i].copy(), float(done_f[i])))
                if done[i]:
                    if succ_flags[i]:
                        tr = ep_traces[i]
                        suc_replay.add_batch(
                            np.stack([x[0] for x in tr], axis=0),
                            np.array([x[1] for x in tr], dtype=np.int64),
                            np.array([x[2] for x in tr], dtype=np.float32),
                            np.stack([x[3] for x in tr], axis=0),
                            np.array([x[4] for x in tr], dtype=np.float32),
                        )
                    ep_traces[i].clear()

        if rnd is not None:
            rnd_fit_buf.append(obs_term.copy())
            if len(rnd_fit_buf) >= 16:
                batch_obs = np.concatenate(rnd_fit_buf, axis=0)
                b_vals, raw_m = rnd.score_and_update(batch_obs, train=True)
                last_intr_mean = float(b_vals.mean())
                last_raw_nov = raw_m
                rnd_fit_buf.clear()

        if np.any(done):
            episodes_done += int(done.sum())
            succ_n = int(np.asarray(info["success"], dtype=bool).sum())
            if succ_n > 0:
                if first_succ_step is None:
                    first_succ_step = env_steps
                    first_succ_ep = episodes_done
                train_successes += succ_n

        obs_np = next_obs

        if replay.size >= 512:
            for _ in range(cfg.sac_updates_per_macro):
                if suc_replay is not None and suc_replay.size >= 16:
                    n_suc = max(1, int(cfg.sac_batch_size * cfg.sac_suc_frac))
                    n_uni = cfg.sac_batch_size - n_suc
                    b_uni = replay.sample(n_uni, rng)
                    b_suc = suc_replay.sample(n_suc, rng)
                    s_np = np.concatenate([b_uni[0], b_suc[0]], axis=0)
                    a_np = np.concatenate([b_uni[1], b_suc[1]], axis=0)
                    r_ext_np = np.concatenate([b_uni[2], b_suc[2]], axis=0)
                    ns_np = np.concatenate([b_uni[3], b_suc[3]], axis=0)
                    d_np = np.concatenate([b_uni[4], b_suc[4]], axis=0)
                else:
                    s_np, a_np, r_ext_np, ns_np, d_np = replay.sample(cfg.sac_batch_size, rng)
                if rnd is not None:
                    # Recompute fresh (decayed) intrinsic bonus at sample time so
                    # stale early curiosity never corrupts late Q-values.
                    r_int_np = rnd.score_single_batch(ns_np)
                    r_tot_np = r_ext_np + r_int_np
                else:
                    r_tot_np = r_ext_np

                s_t = torch.from_numpy(s_np)
                a_t = torch.from_numpy(a_np).unsqueeze(-1)
                r_t = torch.from_numpy(r_tot_np)
                ns_t = torch.from_numpy(ns_np)
                d_t = torch.from_numpy(d_np)

                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    next_logits = agent.actor(ns_t)
                    next_probs = F.softmax(next_logits, dim=-1)
                    next_logp = F.log_softmax(next_logits, dim=-1)
                    nq1 = q1_targ(ns_t)
                    nq2 = q2_targ(ns_t)
                    nq = torch.min(nq1, nq2)
                    v_next = (next_probs * (nq - alpha * next_logp)).sum(dim=-1)
                    target_q = r_t + cfg.sac_gamma * (1.0 - d_t) * v_next

                q1_val = agent.q1(s_t).gather(1, a_t).squeeze(-1)
                q2_val = agent.q2(s_t).gather(1, a_t).squeeze(-1)
                q_loss = F.mse_loss(q1_val, target_q) + F.mse_loss(q2_val, target_q)

                q_opt.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(list(agent.q1.parameters()) + list(agent.q2.parameters()), 5.0)
                q_opt.step()

                logits = agent.actor(s_t)
                probs = F.softmax(logits, dim=-1)
                logp = F.log_softmax(logits, dim=-1)
                with torch.no_grad():
                    q_min = torch.min(agent.q1(s_t), agent.q2(s_t))
                pi_loss = (probs * (alpha * logp - q_min)).sum(dim=-1).mean()

                actor_opt.zero_grad()
                pi_loss.backward()
                nn.utils.clip_grad_norm_(agent.actor.parameters(), 5.0)
                actor_opt.step()

                ent = -(probs.detach() * logp.detach()).sum(dim=-1)
                alpha_loss = (log_alpha.exp() * (ent - target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(np.log(cfg.sac_alpha_min), np.log(cfg.sac_alpha_max))

                # Soft target update
                with torch.no_grad():
                    for p, tp in zip(agent.q1.parameters(), q1_targ.parameters()):
                        tp.data.mul_(1.0 - cfg.sac_tau).add_(cfg.sac_tau * p.data)
                    for p, tp in zip(agent.q2.parameters(), q2_targ.parameters()):
                        tp.data.mul_(1.0 - cfg.sac_tau).add_(cfg.sac_tau * p.data)

    sr, dr = evaluate_skill_policy(
        agent,
        atomic_policy,
        cfg.task_name,
        episodes=cfg.eval_episodes,
        macro_steps=cfg.macro_steps,
        seed=9001,
        randomize_layout=cfg.randomize_layout,
    )
    eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, dr, last_intr_mean, last_raw_nov))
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


def run_stage2(
    cfg: Stage2Config,
    atomic_ckpt: str | Path | None = None,
    atomic_policy: AtomicSkillPolicy | None = None,
) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """Run one Stage 2 seed and return its BottleneckSummary + eval curve."""
    if cfg.method not in ALL_METHODS:
        raise ValueError(f"Unknown method {cfg.method!r}; expected one of {ALL_METHODS}")
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if cfg.method == "scratch_ppo":
        return _run_scratch_ppo(cfg)

    if atomic_policy is None:
        if atomic_ckpt is None:
            raise ValueError("Transfer method requires atomic_ckpt or atomic_policy")
        atomic_policy = load_atomic_policy(atomic_ckpt)

    if cfg.method in ("sac", "sac_rnd", "sac_rnd_suc"):
        return _run_sac_transfer(cfg, atomic_policy)
    return _run_ppo_transfer(cfg, atomic_policy)
