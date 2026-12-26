"""Intrinsic curiosity bonuses operating strictly on raw scene observations.

No milestone labels, task IDs, or privileged signals enter any bonus model.
Includes three scientifically contrasted designs:

1. ``RNDDecaying``: Random Network Distillation normalized by a running RMS
   scale (without batch re-centering) so bonuses genuinely decay as states
   become familiar.
2. ``RNDBatchNorm``: Same RND networks, but standardized per rollout batch
   (``(e - batch_mean) / batch_std`` clamped positive), reproducing the
   non-decaying reward-hacking failure mode observed on SO-101.
3. ``EpisodicNovelty``: RE3-style within-episode nearest-neighbor distance in
   a frozen random feature space, reset at every episode boundary.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RunningRMS:
    """Tracks running root-mean-square scale without re-centering to zero."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.mean_sq = 1.0
        self.count = 0.0
        self.eps = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        batch_ms = float(np.mean(x * x))
        batch_n = float(x.size)
        if self.count == 0.0:
            self.mean_sq = batch_ms
            self.count = batch_n
        else:
            total = self.count + batch_n
            self.mean_sq = (self.mean_sq * self.count + batch_ms * batch_n) / total
            self.count = total

    @property
    def rms(self) -> float:
        return float(np.sqrt(self.mean_sq + self.eps))


class _RNDCore:
    """Shared frozen-target / learned-predictor networks for RND variants."""

    def __init__(self, obs_dim: int, feat_dim: int = 64, lr: float = 1e-3, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(seed + 10_000)
        self.target = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feat_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, feat_dim),
        )
        for net in (self.target, self.predictor):
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0), generator=gen)
                    nn.init.zeros_(m.bias)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self._gen = gen

    @torch.no_grad()
    def raw_error(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32)
        t_feat = self.target(x)
        p_feat = self.predictor(x)
        err = ((p_feat - t_feat) ** 2).mean(dim=-1)
        return err.numpy()

    def update(
        self,
        obs: np.ndarray,
        epochs: int = 1,
        batch_size: int = 256,
        update_proportion: float = 1.0,
    ) -> float:
        x = torch.as_tensor(obs, dtype=torch.float32)
        n = x.shape[0]
        if n == 0:
            return 0.0
        if update_proportion < 1.0:
            k = max(1, int(round(n * update_proportion)))
            sub_idx = torch.randperm(n, generator=self._gen)[:k]
            x = x[sub_idx]
            n = x.shape[0]
        with torch.no_grad():
            target_feat = self.target(x)
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, generator=self._gen)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                pred_feat = self.predictor(x[idx])
                loss = ((pred_feat - target_feat[idx]) ** 2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                last_loss = float(loss.item())
        return last_loss


class RNDDecaying:
    """Decaying RND bonus normalized by running RMS (never re-centered)."""

    def __init__(
        self,
        obs_dim: int,
        coef: float = 0.08,
        lr: float = 8e-4,
        update_epochs: int = 2,
        update_proportion: float = 1.0,
        clip_max: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.core = _RNDCore(obs_dim=obs_dim, lr=lr, seed=seed)
        self.rms = RunningRMS()
        self.coef = coef
        self.update_epochs = update_epochs
        self.update_proportion = update_proportion
        self.clip_max = clip_max

    def score_and_update(self, obs: np.ndarray, train: bool = True) -> tuple[np.ndarray, float]:
        """Score a batch of states ``[N, obs_dim]`` and optionally fit predictor."""
        raw = self.core.raw_error(obs)
        if self.rms.count == 0.0:
            # Lock initial scale from first batch; only update slowly or keep RMS
            # so genuine error decay shrinks the normalized bonus toward 0.
            self.rms.update(raw)
        norm = np.clip(raw / (self.rms.rms + 1e-6), 0.0, self.clip_max)
        bonus = (self.coef * norm).astype(np.float32)
        if train:
            self.core.update(
                obs,
                epochs=self.update_epochs,
                update_proportion=self.update_proportion,
            )
        return bonus, float(np.mean(raw))

    def score_single_batch(self, obs: np.ndarray) -> np.ndarray:
        """Score without updating predictor (for online off-policy stepping)."""
        raw = self.core.raw_error(obs)
        if self.rms.count == 0.0:
            self.rms.update(raw)
        norm = np.clip(raw / (self.rms.rms + 1e-6), 0.0, self.clip_max)
        return (self.coef * norm).astype(np.float32)

    def fit(self, obs: np.ndarray) -> float:
        return self.core.update(obs, epochs=self.update_epochs)


class RNDBatchNorm:
    """Batch-standardized RND bonus (never decays; reward-hacking control)."""

    def __init__(
        self,
        obs_dim: int,
        coef: float = 0.08,
        lr: float = 8e-4,
        update_epochs: int = 2,
        clip_max: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.core = _RNDCore(obs_dim=obs_dim, lr=lr, seed=seed)
        self.coef = coef
        self.update_epochs = update_epochs
        self.clip_max = clip_max

    def score_and_update(self, obs: np.ndarray, train: bool = True) -> tuple[np.ndarray, float]:
        raw = self.core.raw_error(obs)
        mean = float(np.mean(raw))
        std = float(np.std(raw)) + 1e-6
        norm = np.clip((raw - mean) / std, 0.0, self.clip_max)
        bonus = (self.coef * norm).astype(np.float32)
        if train:
            self.core.update(obs, epochs=self.update_epochs)
        return bonus, float(np.mean(raw))


class EpisodicNovelty:
    """Within-episode k-NN novelty in a frozen random feature space (RE3-style)."""

    def __init__(
        self,
        obs_dim: int,
        num_envs: int,
        feat_dim: int = 32,
        k: int = 1,
        coef: float = 0.06,
        seed: int = 0,
    ) -> None:
        gen = torch.Generator().manual_seed(seed + 20_000)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, feat_dim),
        )
        for m in self.encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0), generator=gen)
                nn.init.zeros_(m.bias)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self.num_envs = num_envs
        self.k = k
        self.coef = coef
        self.memories: list[list[np.ndarray]] = [[] for _ in range(num_envs)]

    def reset_envs(self, env_ids: np.ndarray | None = None) -> None:
        if env_ids is None:
            for i in range(self.num_envs):
                self.memories[i].clear()
        else:
            for i in np.asarray(env_ids, dtype=np.int32):
                self.memories[int(i)].clear()

    @torch.no_grad()
    def seed_initial(self, obs: np.ndarray, env_ids: np.ndarray | None = None) -> None:
        feats = self.encoder(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if env_ids is None:
            for i in range(self.num_envs):
                self.memories[i] = [feats[i]]
        else:
            for pos, i in enumerate(np.asarray(env_ids, dtype=np.int32)):
                self.memories[int(i)] = [feats[pos]]

    @torch.no_grad()
    def score_step(self, next_obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """Compute within-episode novelty for each env, then reset memories on done."""
        feats = self.encoder(torch.as_tensor(next_obs, dtype=torch.float32)).numpy()
        bonuses = np.zeros(self.num_envs, dtype=np.float32)
        for i in range(self.num_envs):
            mem = self.memories[i]
            f = feats[i]
            if mem:
                arr = np.stack(mem, axis=0)
                dists = np.linalg.norm(arr - f[None, :], axis=-1)
                if dists.size <= self.k:
                    d_k = float(np.max(dists))
                else:
                    d_k = float(np.partition(dists, self.k - 1)[self.k - 1])
                bonuses[i] = float(self.coef * np.log1p(d_k))
            if dones[i]:
                self.memories[i] = []
            else:
                mem.append(f)
        return bonuses


class NovelDDecaying:
    """Decaying NovelD bonus: positive RND novelty gain gated by within-episode novelty.

    For each transition ``(s, s')``:
        ``delta = max(0, norm_rnd(s') - alpha * norm_rnd(s))``
        ``bonus = coef * delta * log1p(ep_knn_dist(s'))``

    Subtracting ``alpha * norm_rnd(s)`` cancels static per-episode layout novelty
    (which is identical in ``s`` and ``s'``) while preserving crisp decaying spikes
    when interactions change the scene (unlocking, opening drawer, revealing block).
    """

    def __init__(
        self,
        obs_dim: int,
        num_envs: int,
        coef: float = 0.25,
        alpha: float = 0.6,
        lr: float = 8e-4,
        update_epochs: int = 2,
        clip_max: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.rnd = RNDDecaying(
            obs_dim=obs_dim,
            coef=1.0,
            lr=lr,
            update_epochs=update_epochs,
            clip_max=clip_max,
            seed=seed,
        )
        self.episodic = EpisodicNovelty(
            obs_dim=obs_dim,
            num_envs=num_envs,
            coef=1.0,
            seed=seed,
        )
        self.coef = coef
        self.alpha = alpha
        self.clip_max = clip_max

    def seed_initial(self, obs: np.ndarray, env_ids: np.ndarray | None = None) -> None:
        self.episodic.seed_initial(obs, env_ids=env_ids)

    def episodic_step(self, next_obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
        return self.episodic.score_step(next_obs, dones)

    def score_batch_and_update(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        ep_weights: np.ndarray,
        train: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Compute decaying NovelD bonus over ``[N, obs_dim]`` transitions and fit RND."""
        raw_prev = self.rnd.core.raw_error(obs)
        raw_next = self.rnd.core.raw_error(next_obs)
        if self.rnd.rms.count == 0.0:
            self.rnd.rms.update(raw_next)
        scale = self.rnd.rms.rms + 1e-6
        norm_prev = np.clip(raw_prev / scale, 0.0, self.clip_max)
        norm_next = np.clip(raw_next / scale, 0.0, self.clip_max)
        delta = np.maximum(0.0, norm_next - self.alpha * norm_prev)
        bonus = (self.coef * delta * ep_weights).astype(np.float32)
        if train:
            self.rnd.core.update(next_obs, epochs=self.rnd.update_epochs)
        return bonus, float(np.mean(raw_next))
