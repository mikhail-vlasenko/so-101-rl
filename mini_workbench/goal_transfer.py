"""Goal representation study: replacing opaque orthogonal one-hot task vectors.

Compares four bitter-lesson-pilled goal representations inside ONE flat
continuous actor-critic (no discrete routers, no frozen low-level skills, no
hand-crafted milestones):

1. ``onehot`` (control): Opaque 9-slot one-hot vector; slot 8 zero-initialized
   in Stage 1 and activated in Stage 2 (zero semantic overlap).
2. ``goal_obs`` ("goal photo" + hindsight relabeling): Full solved-scene target
   observation ``g in R^31`` concatenated with ``obs``, trained in Stage 1 with
   task goal snapshots plus GCSL-style hindsight relabeling on future states
   ``s_{t+k}``. Tests raw goal-image conditioning (including nuisance coords).
3. ``goal_substate`` (sparse desired-outcome specification): Binary mask ``m``
   plus masked delta ``m * (g - obs)`` naming ONLY the terminal outcome
   predicate (e.g., ``sw_b=1`` or ``block_in_tray=1``), zero intermediate
   prerequisites and zero nuisance gripper/distractor coordinates.
4. ``goal_contrastive`` (self-supervised temporal-distance / HILP latent):
   Trains a state encoder ``phi: R^31 -> R^16`` purely via InfoNCE on Stage 1
   rollout transitions ``(s_t, s_{t+k})`` so Euclidean distance tracks temporal
   reachability, then conditions the policy on the latent goal direction
   ``(normalize(phi(g) - phi(s)), tanh(||phi(g) - phi(s)|| / 4))`` from the
   same single solved-scene snapshot ``g`` (no hand-specified masks; directly
   portable to pixels).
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
import torch.nn.functional as F
from torch.distributions import Normal

from mini_workbench.curiosity import RNDBatchNorm
from mini_workbench.env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    HOLD_BLOCK,
    HOLD_NONE,
    NUM_SKILLS,
    OBS_DIM,
    MiniWorkbenchEnv,
)
from mini_workbench.flat_transfer import (
    COMP_SLOT_IDX,
    TOTAL_TASK_SLOTS,
    _ar1_log_prob,
    _ortho,
)
from mini_workbench.metrics import BottleneckSummary, EvalPoint, summarize_run


GOAL_REPS: tuple[str, ...] = (
    "onehot",
    "goal_obs",
    "goal_substate",
    "goal_contrastive",
    "goal_exemplar",
)

LATENT_DIM = 16
EXEMPLAR_K = 16


def sample_goal_observations(
    task_name: str,
    count: int,
    seed: int = 0,
    init_obs: np.ndarray | None = None,
) -> np.ndarray:
    """Sample genuine solved-scene observations ``[count, OBS_DIM]`` for ``task_name``.

    Unrelated nuisance variables (gripper pose, unrelated switches/sliders) are
    randomized just like taking a real goal snapshot of the solved workbench.
    """
    rng = np.random.default_rng(seed)
    env = MiniWorkbenchEnv(num_envs=count, task_name=task_name, seed=seed)
    env.reset()

    # Randomize nuisance coordinates before enforcing the terminal task condition
    env.ee_pos[:, 0] = rng.uniform(-0.80, 0.80, size=count).astype(np.float32)
    env.ee_pos[:, 1] = rng.uniform(-0.80, 0.80, size=count).astype(np.float32)
    env.grip[:] = rng.choice([0.0, 1.0], size=count).astype(np.float32)
    env.holding[:] = HOLD_NONE
    env.sw_a[:] = rng.choice([0.0, 1.0], size=count).astype(np.float32)
    env.sw_b[:] = rng.choice([0.0, 1.0], size=count).astype(np.float32)
    env.button_c[:] = rng.choice([0.0, 1.0], size=count).astype(np.float32)
    env.drawer_pos[:] = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
    env.slider_pos[:] = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
    env.block_in_drawer[:] = False
    env.block_pos[:, 0] = rng.uniform(-0.35, 0.35, size=count).astype(np.float32)
    env.block_pos[:, 1] = rng.uniform(-0.40, 0.30, size=count).astype(np.float32)

    if task_name == "flip_switch_a":
        env.sw_a[:] = 1.0
    elif task_name == "open_drawer":
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
    elif task_name == "close_drawer":
        env.drawer_pos[:] = rng.uniform(0.0, 0.12, size=count).astype(np.float32)
    elif task_name == "flip_switch_b":
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
        env.sw_b[:] = 1.0
    elif task_name == "pick_block":
        env.holding[:] = HOLD_BLOCK
        env.grip[:] = 1.0
        env.block_in_drawer[:] = False
        env.block_pos[:] = env.ee_pos
    elif task_name == "place_in_tray":
        env.holding[:] = HOLD_NONE
        env.grip[:] = 0.0
        env.block_in_drawer[:] = False
        env.block_pos[:, 0] = env.tray_center[:, 0] + rng.uniform(-0.10, 0.10, size=count).astype(np.float32)
        env.block_pos[:, 1] = env.tray_center[:, 1] + rng.uniform(-0.08, 0.08, size=count).astype(np.float32)
    elif task_name == "toggle_button_c":
        if init_obs is not None:
            env.button_c_init[:] = init_obs[:, 19]
        env.button_c[:] = 1.0 - env.button_c_init
    elif task_name == "slide_bar":
        env.slider_pos[:] = rng.uniform(0.80, 1.0, size=count).astype(np.float32)
        env.holding[:] = HOLD_NONE
    elif task_name == "open_and_flip":
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
        env.sw_b[:] = 1.0
    elif task_name == "unlock_open_flip":
        env.sw_a[:] = 1.0
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
        env.sw_b[:] = 1.0
    elif task_name == "unlock_open_pick_place":
        env.sw_a[:] = 1.0
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
        env.holding[:] = HOLD_NONE
        env.grip[:] = 0.0
        env.block_in_drawer[:] = False
        env.block_pos[:, 0] = env.tray_center[:, 0] + rng.uniform(-0.10, 0.10, size=count).astype(np.float32)
        env.block_pos[:, 1] = env.tray_center[:, 1] + rng.uniform(-0.08, 0.08, size=count).astype(np.float32)
    elif task_name == "double_lock_pick_place":
        env.sw_a[:] = 1.0
        env.slider_pos[:] = rng.uniform(0.80, 1.0, size=count).astype(np.float32)
        env.drawer_pos[:] = rng.uniform(0.78, 1.0, size=count).astype(np.float32)
        env.holding[:] = HOLD_NONE
        env.grip[:] = 0.0
        env.block_in_drawer[:] = False
        env.block_pos[:, 0] = env.tray_center[:, 0] + rng.uniform(-0.10, 0.10, size=count).astype(np.float32)
        env.block_pos[:, 1] = env.tray_center[:, 1] + rng.uniform(-0.08, 0.08, size=count).astype(np.float32)
    else:
        raise ValueError(f"Unhandled task {task_name!r}")

    if not bool(env._check_success().all()):
        raise RuntimeError(f"sample_goal_observations failed success check for {task_name!r}")
    return env.get_obs()


def task_substate_goal(task_name: str, init_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sparse ``(mask, target)`` naming ONLY the terminal outcome predicate.

    Stage 2 compositional tasks specify strictly their terminal condition
    (e.g., ``sw_b=1`` or ``block_in_tray=1``) with ZERO intermediate subgoals.
    """
    n = init_obs.shape[0]
    mask = np.zeros((n, OBS_DIM), dtype=np.float32)
    target = np.zeros((n, OBS_DIM), dtype=np.float32)

    if task_name == "flip_switch_a":
        mask[:, 7] = 1.0
        target[:, 7] = 1.0
    elif task_name == "open_drawer":
        mask[:, 8] = 1.0
        target[:, 8] = 0.90
        mask[:, 10] = 1.0
        target[:, 10] = 1.0
    elif task_name == "close_drawer":
        mask[:, 8] = 1.0
        target[:, 8] = 0.0
        mask[:, 10] = 1.0
        target[:, 10] = 0.0
    elif task_name in ("flip_switch_b", "open_and_flip", "unlock_open_flip"):
        mask[:, 11] = 1.0
        target[:, 11] = 1.0
        mask[:, 14] = 1.0
        target[:, 14] = 1.0
    elif task_name == "pick_block":
        mask[:, 5] = 1.0
        target[:, 5] = 1.0
    elif task_name in ("place_in_tray", "unlock_open_pick_place", "double_lock_pick_place"):
        mask[:, 18] = 1.0
        target[:, 18] = 1.0
    elif task_name == "toggle_button_c":
        mask[:, 19] = 1.0
        target[:, 19] = 1.0 - init_obs[:, 19]
    elif task_name == "slide_bar":
        mask[:, 20] = 1.0
        target[:, 20] = 0.90
        mask[:, 6] = 1.0
        target[:, 6] = 0.0
    else:
        raise ValueError(f"Unhandled task {task_name!r}")
    return mask, target


class TemporalEncoder(nn.Module):
    """Self-supervised temporal-distance encoder ``phi: OBS_DIM -> LATENT_DIM``.

    Trained via InfoNCE so ``||phi(s_t) - phi(s_{t+k})||_2`` is small for
    temporally reachable pairs and large for unrelated states, stripping static
    nuisance variables without task masks.
    """

    def __init__(self, obs_dim: int = OBS_DIM, latent_dim: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, latent_dim), 1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.no_grad()
    def goal_features(self, obs: torch.Tensor, goal_obs: torch.Tensor) -> torch.Tensor:
        z_s = self.forward(obs)
        z_g = self.forward(goal_obs)
        diff = z_g - z_s
        dist = torch.norm(diff, dim=-1, keepdim=True)
        direction = diff / (dist + 1e-4)
        dist_feat = torch.tanh(dist / 4.0)
        return torch.cat([direction, dist_feat], dim=-1)


def goal_feature_dim(goal_rep: str) -> int:
    if goal_rep == "onehot":
        return TOTAL_TASK_SLOTS
    if goal_rep == "goal_obs":
        return OBS_DIM
    if goal_rep == "goal_substate":
        return 2 * OBS_DIM  # [mask, mask * (target - obs)]
    if goal_rep == "goal_contrastive":
        return LATENT_DIM + 1  # [unit_dir, tanh(dist/4)]
    if goal_rep == "goal_exemplar":
        return 2 * OBS_DIM  # [mean(G) - obs, std(G)] from K solved-scene exemplars (zero masks)
    raise ValueError(f"Unknown goal_rep {goal_rep!r}; expected one of {GOAL_REPS}")


class GoalConditionedFlatPolicy(nn.Module):
    """Single flat continuous actor-critic conditioned on a generic goal vector."""

    def __init__(
        self,
        goal_rep: str,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        if goal_rep not in GOAL_REPS:
            raise ValueError(f"Unknown goal_rep {goal_rep!r}; expected one of {GOAL_REPS}")
        self.goal_rep = goal_rep
        self.obs_dim = obs_dim
        self.goal_dim = goal_feature_dim(goal_rep)
        self.act_dim = act_dim
        self.hidden = hidden
        in_dim = obs_dim + self.goal_dim

        self.actor_in = _ortho(nn.Linear(in_dim, hidden), np.sqrt(2.0))
        self.actor_body = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, act_dim), 0.01),
        )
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

        self.encoder: TemporalEncoder | None = (
            TemporalEncoder(obs_dim=obs_dim, latent_dim=LATENT_DIM, hidden=hidden)
            if goal_rep == "goal_contrastive"
            else None
        )

        if goal_rep == "onehot":
            with torch.no_grad():
                self.actor_in.weight[:, obs_dim + COMP_SLOT_IDX].zero_()

    def forward(
        self, obs: torch.Tensor, goal_feat: torch.Tensor
    ) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, goal_feat], dim=-1)
        mean = torch.tanh(self.actor_body(self.actor_in(x)))
        std = self.log_std.clamp(-2.0, 0.25).exp().expand_as(mean)
        return Normal(mean, std), self.v_ext(x).squeeze(-1), self.v_int(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor, goal_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, goal_feat], dim=-1)
        return torch.tanh(self.actor_body(self.actor_in(x)))

    def reset_for_transfer(self, init_log_std: float = -0.35) -> None:
        with torch.no_grad():
            if self.goal_rep == "onehot":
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
        if self.encoder is not None:
            for p in self.encoder.parameters():
                p.requires_grad_(False)


def sample_goal_exemplar_stats(
    task_name: str,
    count: int,
    k: int = EXEMPLAR_K,
    seed: int = 0,
    init_obs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean[count, OBS_DIM], std[count, OBS_DIM])`` over ``k`` solved exemplars.

    Automatically separates invariant required goal coordinates (``std -> 0``)
    from nuisance variables (``std > 0``) purely from solved-scene snapshots,
    with zero hand-crafted masks.
    """
    if init_obs is not None and task_name == "toggle_button_c":
        init_rep = np.repeat(init_obs, k, axis=0)
        samples = sample_goal_observations(task_name, count * k, seed=seed, init_obs=init_rep)
        samples = samples.reshape(count, k, OBS_DIM)
    else:
        samples = sample_goal_observations(task_name, count * k, seed=seed).reshape(count, k, OBS_DIM)
    return samples.mean(axis=1).astype(np.float32), samples.std(axis=1).astype(np.float32)


def _compute_goal_feat(
    goal_rep: str,
    obs_np: np.ndarray,
    slot_idx: np.ndarray | None = None,
    goal_obs_np: np.ndarray | None = None,
    substate_mask: np.ndarray | None = None,
    substate_target: np.ndarray | None = None,
    exemplar_mean: np.ndarray | None = None,
    exemplar_std: np.ndarray | None = None,
    encoder: TemporalEncoder | None = None,
) -> torch.Tensor:
    if goal_rep == "onehot":
        assert slot_idx is not None
        return F.one_hot(torch.from_numpy(slot_idx).long(), num_classes=TOTAL_TASK_SLOTS).float()
    if goal_rep == "goal_obs":
        assert goal_obs_np is not None
        return torch.from_numpy(goal_obs_np.astype(np.float32, copy=False))
    if goal_rep == "goal_substate":
        assert substate_mask is not None and substate_target is not None
        delta = substate_mask * (substate_target - obs_np)
        return torch.from_numpy(np.concatenate([substate_mask, delta], axis=-1).astype(np.float32))
    if goal_rep == "goal_contrastive":
        assert goal_obs_np is not None and encoder is not None
        return encoder.goal_features(
            torch.from_numpy(obs_np.astype(np.float32, copy=False)),
            torch.from_numpy(goal_obs_np.astype(np.float32, copy=False)),
        )
    if goal_rep == "goal_exemplar":
        assert exemplar_mean is not None and exemplar_std is not None
        delta = exemplar_mean - obs_np
        return torch.from_numpy(np.concatenate([delta, exemplar_std], axis=-1).astype(np.float32))
    raise ValueError(f"Unknown goal_rep {goal_rep!r}")


@dataclass(frozen=True)
class GoalStage1Config:
    goal_rep: str
    seed: int = 0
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
    hidden: int = 128
    # Self-supervised auxiliary updates (goal_obs / goal_contrastive)
    her_updates_per_iter: int = 2
    her_batch_size: int = 256
    her_coef: float = 0.15
    contrastive_updates_per_iter: int = 2
    contrastive_batch_size: int = 256
    contrastive_temp: float = 0.25


def _sample_temporal_pairs(
    buf_obs: torch.Tensor,
    buf_act: torch.Tensor,
    buf_done: torch.Tensor,
    batch_size: int,
    rng: np.random.Generator,
    max_horizon: int = 14,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid same-episode ``(s_t, a_t, s_{t+k})`` tuples from a rollout."""
    T, N, _ = buf_obs.shape
    done_np = buf_done.numpy() > 0.5
    # Build episode segment ids per env so pairs never cross a reset boundary
    seg_id = np.zeros((T, N), dtype=np.int32)
    for t in range(1, T):
        seg_id[t] = seg_id[t - 1] + done_np[t - 1].astype(np.int32)

    s_list: list[int] = []
    e_list: list[int] = []
    g_list: list[int] = []
    attempts = 0
    max_attempts = batch_size * 8
    while len(s_list) < batch_size and attempts < max_attempts:
        rem = batch_size - len(s_list)
        cand = rem * 2
        t0 = rng.integers(0, T - 1, size=cand)
        env_i = rng.integers(0, N, size=cand)
        dt = rng.integers(1, max_horizon + 1, size=cand)
        t1 = np.minimum(T - 1, t0 + dt)
        valid = (t1 > t0) & (seg_id[t0, env_i] == seg_id[t1, env_i])
        for a, b, c in zip(t0[valid], env_i[valid], t1[valid]):
            s_list.append(int(a))
            e_list.append(int(b))
            g_list.append(int(c))
            if len(s_list) >= batch_size:
                break
        attempts += cand

    t0_t = torch.tensor(s_list, dtype=torch.long)
    e_t = torch.tensor(e_list, dtype=torch.long)
    t1_t = torch.tensor(g_list, dtype=torch.long)
    return buf_obs[t0_t, e_t], buf_act[t0_t, e_t], buf_obs[t1_t, e_t]


@torch.no_grad()
def evaluate_goal_stage1(
    policy: GoalConditionedFlatPolicy,
    episodes_per_skill: int = 64,
    seed: int = 999,
    max_steps: int = 24,
) -> dict[str, float]:
    policy.eval()
    results: dict[str, float] = {}
    for s_idx, skill_name in enumerate(ATOMIC_SKILLS):
        env = MiniWorkbenchEnv(num_envs=episodes_per_skill, task_name=skill_name, seed=seed + s_idx, max_steps=max_steps)
        obs = env.reset()
        slot_np = np.full(episodes_per_skill, s_idx, dtype=np.int64)
        goal_obs_np = (
            sample_goal_observations(skill_name, episodes_per_skill, seed=seed + 500 + s_idx, init_obs=obs)
            if policy.goal_rep in ("goal_obs", "goal_contrastive")
            else None
        )
        mask_np, targ_np = (
            task_substate_goal(skill_name, obs) if policy.goal_rep == "goal_substate" else (None, None)
        )
        ex_mean_np, ex_std_np = (
            sample_goal_exemplar_stats(skill_name, episodes_per_skill, seed=seed + 500 + s_idx, init_obs=obs)
            if policy.goal_rep == "goal_exemplar"
            else (None, None)
        )
        last_succ = np.zeros(episodes_per_skill, dtype=bool)
        for _ in range(max_steps):
            gf = _compute_goal_feat(
                policy.goal_rep,
                obs,
                slot_idx=slot_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            act = policy.act_deterministic(torch.from_numpy(obs), gf).numpy()
            obs, _, _, info = env.step(act, auto_reset=False)
            last_succ = info["success"]
        results[skill_name] = float(last_succ.mean())
    policy.train()
    return results


@torch.no_grad()
def evaluate_zeroshot_tail(policy: GoalConditionedFlatPolicy, seed: int = 4242) -> dict[str, float]:
    """Diagnostic: 0-step zero-shot completion of Stage 2's FINAL step before any Stage 2 RL.

    - ``unlock_open_flip`` tail: drop policy into ``sw_a=1, drawer_open=1`` and check if it flips switch B.
    - ``unlock_open_pick_place`` tail: drop policy into ``holding_block=1`` and check if it places block in tray.
    """
    policy.eval()
    out: dict[str, float] = {}
    episodes = 64
    rng = np.random.default_rng(seed)

    for task_name in ("unlock_open_flip", "unlock_open_pick_place"):
        env = MiniWorkbenchEnv(num_envs=episodes, task_name=task_name, seed=seed, max_steps=28)
        env.reset()
        if task_name == "unlock_open_flip":
            env.sw_a[:] = 1.0
            env.drawer_pos[:] = rng.uniform(0.80, 1.0, size=episodes).astype(np.float32)
        else:
            env.sw_a[:] = 1.0
            env.drawer_pos[:] = rng.uniform(0.80, 1.0, size=episodes).astype(np.float32)
            env.holding[:] = HOLD_BLOCK
            env.grip[:] = 1.0
            env.block_in_drawer[:] = False
            env.block_pos[:] = env.ee_pos
        obs = env.get_obs()
        slot_np = np.full(episodes, COMP_SLOT_IDX, dtype=np.int64)
        # Single solved-scene example snapshot shared across all eval episodes
        g_single = sample_goal_observations(task_name, 1, seed=seed + 77)
        goal_obs_np = np.repeat(g_single, episodes, axis=0) if policy.goal_rep in ("goal_obs", "goal_contrastive") else None
        mask_np, targ_np = task_substate_goal(task_name, obs) if policy.goal_rep == "goal_substate" else (None, None)
        if policy.goal_rep == "goal_exemplar":
            em1, es1 = sample_goal_exemplar_stats(task_name, 1, seed=seed + 77)
            ex_mean_np, ex_std_np = np.repeat(em1, episodes, axis=0), np.repeat(es1, episodes, axis=0)
        else:
            ex_mean_np, ex_std_np = None, None

        solved = np.zeros(episodes, dtype=bool)
        active = np.ones(episodes, dtype=bool)
        for _ in range(28):
            if not np.any(active):
                break
            gf = _compute_goal_feat(
                policy.goal_rep,
                obs,
                slot_idx=slot_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            act = policy.act_deterministic(torch.from_numpy(obs), gf).numpy()
            obs, _, done, info = env.step(act, auto_reset=False)
            solved |= active & info["success"]
            active &= ~done
        out[task_name] = float(solved.mean())
    policy.train()
    return out


def train_goal_stage1(cfg: GoalStage1Config, out_dir: str | Path) -> dict[str, object]:
    """Train Stage 1 flat policy under ``cfg.goal_rep`` across all 8 atomic skills."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 50_000)

    envs = [
        MiniWorkbenchEnv(num_envs=cfg.envs_per_skill, task_name=skill, seed=cfg.seed * 100 + i)
        for i, skill in enumerate(ATOMIC_SKILLS)
    ]
    total_envs = cfg.envs_per_skill * NUM_SKILLS
    slot_ids_np = np.repeat(np.arange(NUM_SKILLS, dtype=np.int64), cfg.envs_per_skill)

    policy = GoalConditionedFlatPolicy(goal_rep=cfg.goal_rep, hidden=cfg.hidden)
    pol_params = [p for n, p in policy.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.Adam(pol_params, lr=cfg.lr, eps=1e-5)
    enc_opt = (
        torch.optim.Adam(policy.encoder.parameters(), lr=1.0e-3, eps=1e-5)
        if policy.encoder is not None
        else None
    )

    obs_parts = [e.reset() for e in envs]
    obs_np = np.concatenate(obs_parts, axis=0)

    # Per-env active goal state (refreshed whenever an env resets)
    goal_obs_np = np.zeros((total_envs, OBS_DIM), dtype=np.float32)
    mask_np = np.zeros((total_envs, OBS_DIM), dtype=np.float32)
    targ_np = np.zeros((total_envs, OBS_DIM), dtype=np.float32)
    ex_mean_np = np.zeros((total_envs, OBS_DIM), dtype=np.float32)
    ex_std_np = np.zeros((total_envs, OBS_DIM), dtype=np.float32)

    def _refresh_goals(s_idx: int, local_ids: np.ndarray, local_obs: np.ndarray) -> None:
        if local_ids.size == 0:
            return
        skill = ATOMIC_SKILLS[s_idx]
        g_ids = s_idx * cfg.envs_per_skill + local_ids
        if cfg.goal_rep in ("goal_obs", "goal_contrastive"):
            goal_obs_np[g_ids] = sample_goal_observations(
                skill,
                int(local_ids.size),
                seed=int(rng.integers(0, 2**31 - 1)),
                init_obs=local_obs,
            )
        elif cfg.goal_rep == "goal_substate":
            m, tg = task_substate_goal(skill, local_obs)
            mask_np[g_ids] = m
            targ_np[g_ids] = tg
        elif cfg.goal_rep == "goal_exemplar":
            em, es = sample_goal_exemplar_stats(
                skill,
                int(local_ids.size),
                seed=int(rng.integers(0, 2**31 - 1)),
                init_obs=local_obs,
            )
            ex_mean_np[g_ids] = em
            ex_std_np[g_ids] = es

    for s_idx in range(NUM_SKILLS):
        all_local = np.arange(cfg.envs_per_skill, dtype=np.int32)
        _refresh_goals(s_idx, all_local, obs_parts[s_idx])

    T = cfg.rollout_steps
    g_dim = policy.goal_dim
    buf_obs = torch.zeros((T, total_envs, OBS_DIM))
    buf_gf = torch.zeros((T, total_envs, g_dim))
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
            gf_t = _compute_goal_feat(
                cfg.goal_rep,
                obs_np,
                slot_idx=slot_ids_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            with torch.no_grad():
                dist, v_e, _ = policy(obs_t, gf_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)
            buf_obs[t] = obs_t
            buf_gf[t] = gf_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_val[t] = v_e

            act_np = act_t.numpy()
            next_parts, rew_parts, done_parts = [], [], []
            for s_idx, env in enumerate(envs):
                lo = s_idx * cfg.envs_per_skill
                hi = lo + cfg.envs_per_skill
                no, rw, dn, _ = env.step(act_np[lo:hi], auto_reset=True)
                if np.any(dn):
                    done_local = np.nonzero(dn)[0]
                    _refresh_goals(s_idx, done_local, no[done_local])
                next_parts.append(no)
                rew_parts.append(rw)
                done_parts.append(dn.astype(np.float32))
            obs_np = np.concatenate(next_parts, axis=0)
            buf_rew[t] = torch.from_numpy(np.concatenate(rew_parts, axis=0))
            buf_done[t] = torch.from_numpy(np.concatenate(done_parts, axis=0))

        # 1. Self-supervised temporal contrastive encoder update (goal_contrastive only)
        if policy.encoder is not None and enc_opt is not None:
            for _ in range(cfg.contrastive_updates_per_iter):
                s0, _, s1 = _sample_temporal_pairs(
                    buf_obs, buf_act, buf_done, cfg.contrastive_batch_size, rng
                )
                z0 = policy.encoder(s0)
                z1 = policy.encoder(s1)
                dists = torch.cdist(z0, z1, p=2)
                logits = -dists / cfg.contrastive_temp
                labels = torch.arange(s0.shape[0], dtype=torch.long)
                c_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                reg = 1e-3 * (z0.pow(2).mean() + z1.pow(2).mean())
                enc_opt.zero_grad()
                (c_loss + reg).backward()
                nn.utils.clip_grad_norm_(policy.encoder.parameters(), 1.0)
                enc_opt.step()

        with torch.no_grad():
            last_gf = _compute_goal_feat(
                cfg.goal_rep,
                obs_np,
                slot_idx=slot_ids_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            _, last_val, _ = policy(torch.from_numpy(obs_np), last_gf)

        adv = torch.zeros_like(buf_rew)
        gae = torch.zeros(total_envs)
        for t in reversed(range(T)):
            nt = 1.0 - buf_done[t]
            nv = last_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + cfg.gamma * nv * nt - buf_val[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + buf_val

        adv_norm = adv.clone()
        for s_idx in range(NUM_SKILLS):
            lo = s_idx * cfg.envs_per_skill
            hi = lo + cfg.envs_per_skill
            sl = adv_norm[:, lo:hi]
            adv_norm[:, lo:hi] = (sl - sl.mean()) / (sl.std() + 1e-8)

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_gf = buf_gf.reshape(-1, g_dim)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv_norm.reshape(-1)
        b_ret = ret.reshape(-1)
        batch_size = b_obs.shape[0]

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(batch_size)
            for s in range(0, batch_size, cfg.minibatch_size):
                mb = perm[s : s + cfg.minibatch_size]
                dist, new_v, _ = policy(b_obs[mb], b_gf[mb])
                new_logp = dist.log_prob(b_act[mb]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1)
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb]
                loss = (
                    -torch.min(surr1, surr2).mean()
                    + cfg.vf_coef * 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                    - cfg.ent_coef * ent.mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pol_params, 0.5)
                optimizer.step()

        # 2. Hindsight relabeling (GCSL-style aux loss for goal_obs and goal_contrastive)
        if cfg.goal_rep in ("goal_obs", "goal_contrastive"):
            for _ in range(cfg.her_updates_per_iter):
                s0, a0, s1 = _sample_temporal_pairs(buf_obs, buf_act, buf_done, cfg.her_batch_size, rng)
                if cfg.goal_rep == "goal_obs":
                    her_gf = s1
                else:
                    assert policy.encoder is not None
                    her_gf = policy.encoder.goal_features(s0, s1)
                dist_h, _, _ = policy(s0, her_gf)
                dist_det = Normal(dist_h.loc, dist_h.scale.detach())
                her_loss = -cfg.her_coef * dist_det.log_prob(a0.clamp(-1.0, 1.0)).sum(dim=-1).mean()
                optimizer.zero_grad()
                her_loss.backward()
                nn.utils.clip_grad_norm_(pol_params, 0.5)
                optimizer.step()

        if cfg.goal_rep == "onehot":
            with torch.no_grad():
                policy.actor_in.weight[:, OBS_DIM + COMP_SLOT_IDX].zero_()

        if update % 175 == 0 or update == cfg.num_updates:
            ev = evaluate_goal_stage1(policy, episodes_per_skill=64, seed=1000 + update)
            print(
                f"[Goal Stage 1 | {cfg.goal_rep:16s}] upd={update:4d}/{cfg.num_updates} "
                f"elapsed={time.perf_counter() - t0:.1f}s mean_sr={np.mean(list(ev.values())):.3f} "
                f"min_sr={np.min(list(ev.values())):.3f}",
                flush=True,
            )

    final_ev = evaluate_goal_stage1(policy, episodes_per_skill=128, seed=7777, max_steps=24)
    zs_tail = evaluate_zeroshot_tail(policy, seed=4242)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"stage1_{cfg.goal_rep}.pt"
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "goal_rep": cfg.goal_rep,
            "hidden": cfg.hidden,
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "seed": cfg.seed,
            "eval_24ticks": final_ev,
            "zeroshot_tail": zs_tail,
        },
        ckpt,
    )
    summary = {
        "goal_rep": cfg.goal_rep,
        "checkpoint": str(ckpt),
        "elapsed_sec": time.perf_counter() - t0,
        "eval_24ticks": final_ev,
        "mean_success": float(np.mean(list(final_ev.values()))),
        "min_success": float(np.min(list(final_ev.values()))),
        "zeroshot_tail": zs_tail,
    }
    (out / f"stage1_{cfg.goal_rep}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_goal_stage1(ckpt_path: str | Path) -> GoalConditionedFlatPolicy:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pol = GoalConditionedFlatPolicy(
        goal_rep=data["goal_rep"],
        obs_dim=data["obs_dim"],
        act_dim=data["act_dim"],
        hidden=data["hidden"],
    )
    pol.load_state_dict(data["state_dict"])
    return pol


@dataclass(frozen=True)
class GoalStage2Config:
    task_name: str
    goal_rep: str
    seed: int = 0
    total_env_steps: int = 2_000_000
    eval_every_steps: int = 80_000
    eval_episodes: int = 64
    num_envs: int = 64
    rollout_steps: int = 64
    max_episode_steps: int | None = None
    ar1_rho: float = 0.70
    init_log_std: float = -0.35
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
    rnd_bn_coef: float = 0.04
    gate_sr: float = 0.50
    hidden: int = 128


@torch.no_grad()
def evaluate_goal_stage2(
    policy: GoalConditionedFlatPolicy,
    task_name: str,
    goal_snapshot: np.ndarray | None,
    exemplar_stats: tuple[np.ndarray, np.ndarray] | None = None,
    episodes: int = 64,
    seed: int = 9001,
    max_steps: int | None = None,
) -> float:
    env = MiniWorkbenchEnv(num_envs=episodes, task_name=task_name, seed=seed, max_steps=max_steps)
    obs = env.reset()
    slot_np = np.full(episodes, COMP_SLOT_IDX, dtype=np.int64)
    goal_obs_np = np.repeat(goal_snapshot, episodes, axis=0) if goal_snapshot is not None else None
    mask_np, targ_np = task_substate_goal(task_name, obs) if policy.goal_rep == "goal_substate" else (None, None)
    ex_mean_np = np.repeat(exemplar_stats[0], episodes, axis=0) if exemplar_stats is not None else None
    ex_std_np = np.repeat(exemplar_stats[1], episodes, axis=0) if exemplar_stats is not None else None

    solved = np.zeros(episodes, dtype=bool)
    active = np.ones(episodes, dtype=bool)
    for _ in range(env.max_steps):
        if not np.any(active):
            break
        gf = _compute_goal_feat(
            policy.goal_rep,
            obs,
            slot_idx=slot_np,
            goal_obs_np=goal_obs_np,
            substate_mask=mask_np,
            substate_target=targ_np,
            exemplar_mean=ex_mean_np,
            exemplar_std=ex_std_np,
            encoder=policy.encoder,
        )
        act = policy.act_deterministic(torch.from_numpy(obs), gf).numpy()
        obs, _, done, info = env.step(act, auto_reset=False)
        solved |= active & info["success"]
        active &= ~done
    return float(solved.mean())


def run_goal_stage2(
    cfg: GoalStage2Config,
    stage1_ckpt: str | Path | None = None,
    stage1_policy: GoalConditionedFlatPolicy | None = None,
) -> tuple[BottleneckSummary, list[EvalPoint]]:
    """Run one Stage 2 flat transfer seed with Gated BN-RND under ``cfg.goal_rep``."""
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if stage1_policy is not None:
        policy = GoalConditionedFlatPolicy(goal_rep=stage1_policy.goal_rep, hidden=stage1_policy.hidden)
        policy.load_state_dict(stage1_policy.state_dict())
    else:
        if stage1_ckpt is None:
            raise ValueError("Requires stage1_ckpt or stage1_policy")
        policy = load_goal_stage1(stage1_ckpt)

    if policy.goal_rep != cfg.goal_rep:
        raise ValueError(f"Checkpoint goal_rep={policy.goal_rep!r} != cfg.goal_rep={cfg.goal_rep!r}")

    policy.reset_for_transfer(init_log_std=cfg.init_log_std)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    lr_now = cfg.lr
    optimizer = torch.optim.Adam(trainable, lr=lr_now, eps=1e-5)

    rnd_bn = RNDBatchNorm(OBS_DIM, coef=cfg.rnd_bn_coef, update_epochs=1, seed=cfg.seed)

    # Single realistic goal snapshot ("1 photo of the finished workbench") shared across the run
    goal_snapshot: np.ndarray | None = (
        sample_goal_observations(cfg.task_name, 1, seed=cfg.seed + 70_000)
        if cfg.goal_rep in ("goal_obs", "goal_contrastive")
        else None
    )
    exemplar_stats: tuple[np.ndarray, np.ndarray] | None = (
        sample_goal_exemplar_stats(cfg.task_name, 1, seed=cfg.seed + 70_000)
        if cfg.goal_rep == "goal_exemplar"
        else None
    )

    env = MiniWorkbenchEnv(
        num_envs=cfg.num_envs,
        task_name=cfg.task_name,
        seed=cfg.seed,
        max_steps=cfg.max_episode_steps,
    )
    obs_np = env.reset()
    N = cfg.num_envs
    T = cfg.rollout_steps
    g_dim = policy.goal_dim

    slot_np = np.full(N, COMP_SLOT_IDX, dtype=np.int64)
    goal_obs_np = np.repeat(goal_snapshot, N, axis=0) if goal_snapshot is not None else None
    mask_np, targ_np = task_substate_goal(cfg.task_name, obs_np) if cfg.goal_rep == "goal_substate" else (None, None)
    ex_mean_np = np.repeat(exemplar_stats[0], N, axis=0) if exemplar_stats is not None else None
    ex_std_np = np.repeat(exemplar_stats[1], N, axis=0) if exemplar_stats is not None else None

    buf_obs = torch.zeros((T, N, OBS_DIM))
    buf_gf = torch.zeros((T, N, g_dim))
    buf_next_real = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    buf_act = torch.zeros((T, N, ACT_DIM))
    buf_logp = torch.zeros((T, N))
    buf_prev_noise = torch.zeros((T, N, ACT_DIM))
    buf_has_prev = torch.zeros((T, N), dtype=torch.bool)
    buf_rew_ext = torch.zeros((T, N))
    buf_rew_int = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_v_ext = torch.zeros((T, N))
    buf_v_int = torch.zeros((T, N))

    prev_noise = torch.zeros((N, ACT_DIM))
    has_prev = torch.zeros(N, dtype=torch.bool)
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
            sr = evaluate_goal_stage2(
                policy,
                cfg.task_name,
                goal_snapshot=goal_snapshot,
                exemplar_stats=exemplar_stats,
                episodes=cfg.eval_episodes,
                seed=9001,
                max_steps=cfg.max_episode_steps,
            )
            eval_history.append(
                EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, last_intr_mean, last_raw_nov)
            )
            next_eval_at += cfg.eval_every_steps

        rolling_sr = float(np.mean(recent_outcomes)) if len(recent_outcomes) >= 16 else 0.0
        sr_gate = float(np.clip(1.0 - rolling_sr / max(cfg.gate_sr, 1e-6), 0.0, 1.0))

        for t in range(T):
            obs_t = torch.from_numpy(obs_np)
            gf_t = _compute_goal_feat(
                cfg.goal_rep,
                obs_np,
                slot_idx=slot_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            with torch.no_grad():
                dist, v_e, v_i = policy(obs_t, gf_t)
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

            buf_obs[t] = obs_t
            buf_gf[t] = gf_t
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_prev_noise[t] = prev_noise
            buf_has_prev[t] = has_prev
            buf_v_ext[t] = v_e
            buf_v_int[t] = v_i

            act_np = act_t.numpy()
            next_obs, rew_ext, done, info = env.step(act_np, auto_reset=False)
            obs_term = next_obs.copy()
            env_steps += N

            buf_next_real[t] = obs_term
            buf_rew_ext[t] = torch.from_numpy(rew_ext)
            buf_done[t] = torch.from_numpy(done.astype(np.float32))

            if np.any(done):
                done_ids = np.nonzero(done)[0]
                succ_arr = info["success"]
                for i in done_ids:
                    recent_outcomes.append(1.0 if succ_arr[i] else 0.0)
                episodes_done += int(done.sum())
                succ_n = int(succ_arr.sum())
                if succ_n > 0:
                    if first_succ_step is None:
                        first_succ_step = env_steps
                        first_succ_ep = episodes_done
                    train_successes += succ_n
                next_obs = env.reset(done_ids)

            done_t = torch.from_numpy(done)
            prev_noise = torch.where(done_t.unsqueeze(-1), torch.zeros_like(noise), noise)
            has_prev = ~done_t
            obs_np = next_obs

        b_flat, raw_m = rnd_bn.score_and_update(buf_next_real.reshape(-1, OBS_DIM), train=True)
        b_flat = b_flat * sr_gate
        buf_rew_int = torch.from_numpy(b_flat.reshape(T, N))
        last_intr_mean = float(b_flat.mean())
        last_raw_nov = raw_m

        with torch.no_grad():
            last_gf = _compute_goal_feat(
                cfg.goal_rep,
                obs_np,
                slot_idx=slot_np,
                goal_obs_np=goal_obs_np,
                substate_mask=mask_np,
                substate_target=targ_np,
                exemplar_mean=ex_mean_np,
                exemplar_std=ex_std_np,
                encoder=policy.encoder,
            )
            _, last_ve, last_vi = policy(torch.from_numpy(obs_np), last_gf)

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

            nvi = last_vi if t == T - 1 else buf_v_int[t + 1]
            di = buf_rew_int[t] + cfg.gamma_int * nvi - buf_v_int[t]
            gae_i = di + cfg.gamma_int * cfg.gae_lambda * gae_i
            adv_i[t] = gae_i

        ret_e = adv_e + buf_v_ext
        ret_i = adv_i + buf_v_int
        adv_tot = adv_e + adv_i

        b_obs = buf_obs.reshape(-1, OBS_DIM)
        b_gf = buf_gf.reshape(-1, g_dim)
        b_act = buf_act.reshape(-1, ACT_DIM)
        b_logp = buf_logp.reshape(-1)
        b_pn = buf_prev_noise.reshape(-1, ACT_DIM)
        b_hp = buf_has_prev.reshape(-1)
        b_adv = adv_tot.reshape(-1)
        b_re = ret_e.reshape(-1)
        b_ri = ret_i.reshape(-1)

        adv_std = b_adv.std()
        if adv_std > 1e-3:
            b_adv = (b_adv - b_adv.mean()) / (adv_std + 1e-3)
        else:
            b_adv = b_adv - b_adv.mean()

        n_b = b_obs.shape[0]
        kl_list: list[float] = []
        stop_early = False
        for _ in range(cfg.ppo_epochs):
            if stop_early:
                break
            perm = torch.randperm(n_b)
            for s in range(0, n_b, cfg.minibatch_size):
                mb = perm[s : s + cfg.minibatch_size]
                dist, new_ve, new_vi = policy(b_obs[mb], b_gf[mb])
                new_logp, ent = _ar1_log_prob(dist.loc, dist.scale, b_act[mb], b_pn[mb], b_hp[mb], rho)
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                kl_list.append(approx_kl)
                if approx_kl > cfg.kl_stop:
                    stop_early = True
                    break
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb]
                pi_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((new_ve - b_re[mb]) ** 2).mean() + 0.5 * ((new_vi - b_ri[mb]) ** 2).mean()
                loss = pi_loss + 0.5 * vf_loss - cfg.ent_coef * ent.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, 0.5)
                optimizer.step()

        if kl_list:
            mean_kl = float(np.mean(kl_list))
            if mean_kl > 1.5 * cfg.desired_kl:
                lr_now = max(cfg.min_lr, lr_now / 1.3)
            elif mean_kl < 0.5 * cfg.desired_kl:
                lr_now = min(cfg.max_lr, lr_now * 1.2)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

    sr = evaluate_goal_stage2(
        policy,
        cfg.task_name,
        goal_snapshot=goal_snapshot,
        exemplar_stats=exemplar_stats,
        episodes=cfg.eval_episodes,
        seed=9001,
        max_steps=cfg.max_episode_steps,
    )
    eval_history.append(EvalPoint(env_steps, episodes_done, train_successes, sr, 0.0, last_intr_mean, last_raw_nov))
    summary = summarize_run(
        task=cfg.task_name,
        method=cfg.goal_rep,
        seed=cfg.seed,
        total_env_steps=env_steps,
        first_success_step=first_succ_step,
        first_success_episode=first_succ_ep,
        total_train_successes=train_successes,
        eval_history=eval_history,
    )
    return summary, eval_history


def _run_stage1_worker(args: tuple[GoalStage1Config, str]) -> dict[str, object]:
    cfg, out_dir = args
    return train_goal_stage1(cfg, out_dir)


def _run_stage2_worker(args: tuple[GoalStage2Config, str]) -> dict[str, object]:
    cfg, ckpt = args
    t0 = time.perf_counter()
    summary, hist = run_goal_stage2(cfg, stage1_ckpt=ckpt)
    return {
        "summary": summary.to_dict(),
        "history": [asdict(pt) for pt in hist],
        "elapsed_sec": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Goal representation study for flat continuous transfer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="Train Stage 1 policies for selected goal representations.")
    p1.add_argument("--out", type=str, default="outputs/mini_workbench/goal_stage1")
    p1.add_argument("--goal-reps", nargs="+", default=list(GOAL_REPS))
    p1.add_argument("--updates", type=int, default=700)
    p1.add_argument("--hidden", type=int, default=128)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--workers", type=int, default=4)

    p2 = sub.add_parser("stage2", help="Run multi-seed Stage 2 goal representation comparison.")
    p2.add_argument("--stage1-dir", type=str, default="outputs/mini_workbench/goal_stage1")
    p2.add_argument("--out", type=str, default="outputs/mini_workbench/goal_stage2")
    p2.add_argument("--tasks", nargs="+", default=["unlock_open_flip", "unlock_open_pick_place"])
    p2.add_argument("--goal-reps", nargs="+", default=list(GOAL_REPS))
    p2.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p2.add_argument("--steps", type=int, default=2_000_000)
    p2.add_argument("--eval-every", type=int, default=80_000)
    p2.add_argument("--workers", type=int, default=10)

    args = parser.parse_args()
    if args.cmd == "stage1":
        jobs = [
            (GoalStage1Config(goal_rep=gr, seed=args.seed, num_updates=args.updates, hidden=args.hidden), args.out)
            for gr in args.goal_reps
        ]
        summaries: dict[str, object] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for res in pool.map(_run_stage1_worker, jobs):
                summaries[str(res["goal_rep"])] = res
        print(json.dumps(summaries, indent=2), flush=True)
    else:
        s1_dir = Path(args.stage1_dir)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        jobs = [
            (
                GoalStage2Config(
                    task_name=task,
                    goal_rep=gr,
                    seed=seed,
                    total_env_steps=args.steps,
                    eval_every_steps=args.eval_every,
                ),
                str(s1_dir / f"stage1_{gr}.pt"),
            )
            for task in args.tasks
            for gr in args.goal_reps
            for seed in args.seeds
        ]
        t0 = time.perf_counter()
        results: list[dict[str, object]] = []
        print(f"Launching {len(jobs)} goal-rep Stage 2 runs across {args.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_stage2_worker, j): j[0] for j in jobs}
            done_n = 0
            for fut in as_completed(futs):
                cfg = futs[fut]
                res = fut.result()
                results.append(res)
                done_n += 1
                s = res["summary"]
                print(
                    f"  [{done_n:3d}/{len(jobs)}] {cfg.task_name:22s} {cfg.goal_rep:16s} s={cfg.seed} "
                    f"disc={str(s['discovered']):5s} 1st={s['steps_to_first_success']:9.0f} "
                    f"conv80={str(s['converted_80']):5s} peak={s['peak_eval_success']:.2f} "
                    f"last3={s['last3_eval_success']:.2f} coll={str(s['collapsed']):5s} ({res['elapsed_sec']:.1f}s)",
                    flush=True,
                )
        results.sort(key=lambda r: (r["summary"]["task"], args.goal_reps.index(r["summary"]["method"]), r["summary"]["seed"]))
        payload = {
            "mode": "flat_goal_representation",
            "tasks": args.tasks,
            "methods": args.goal_reps,
            "seeds": args.seeds,
            "stage1_dir": str(s1_dir),
            "total_env_steps": args.steps,
            "eval_every_steps": args.eval_every,
            "elapsed_sec": time.perf_counter() - t0,
            "runs": results,
        }
        raw_path = out / "goal_benchmark_results.json"
        raw_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved {len(results)} goal-rep runs to {raw_path} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
