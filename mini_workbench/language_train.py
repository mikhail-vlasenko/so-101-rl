"""CPU policy-gradient training on the language desk.

Sample paired Gaussian actions with opposite noise. Subtracting the mean
action's baseline cancels exactly in the pair. Each move gets dense local
feedback, and the first gets an additional bonus for finishing both moves.
No goal attributes, phase labels or reward features enter the policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from mini_workbench.language_desk import FEATURES, Desk, Scene, contact, reset
from mini_workbench.language_goals import ATOMIC, COVERED, GOALS, SEEN, TEXT_DIM, Goal

BATCH = 256
CHECK = 25
GATE = 0.8
JOINT = (*ATOMIC, "place", "retrieve")
TRAIN = {
    v: torch.tensor([i for i, g in enumerate(GOALS) if g.verb == v and g.split == "train"])
    for v in JOINT
}


# Reuse the atomic request for a covered scene, keeping the same physical
# goal. These extra captions contain no words about the case or latch.
GENERIC = torch.tensor(
    [
        GOALS.index(Goal("pick" if g.verb == "retrieve" else "touch", g.color, g.shape))
        if g.verb in COVERED
        else i
        for i, g in enumerate(GOALS)
    ]
)


@dataclass(frozen=True)
class Setting:
    fusion: str
    gated: bool
    dropout: float
    random_text: bool = False
    preview: bool = False
    generic: bool = False


class Policy(nn.Module):
    """One soft spatial readout and one jaw command. No discrete site sampling."""

    def __init__(self, setting: Setting):
        super().__init__()
        self.project = nn.Sequential(
            nn.Dropout(setting.dropout), nn.Linear(TEXT_DIM, 32), nn.LayerNorm(32)
        )
        self.context = nn.Sequential(nn.Linear(34, 64), nn.SiLU())
        self.grip = nn.Sequential(nn.Linear(64, 1), nn.Softsign())
        self.site = nn.Linear(FEATURES, 32)
        self.fusion = setting.fusion
        self.preview = setting.preview
        if self.fusion == "film":
            self.modulate = nn.Linear(64, 64)
        elif self.fusion == "concat":
            self.mix = nn.Linear(96, 32)
        else:
            raise ValueError(self.fusion)
        self.score = nn.Sequential(nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 1))

    def attend(
        self, scene: Scene, z: Tensor, sites: Tensor, closed: Tensor
    ) -> tuple[Tensor, Tensor]:
        state = torch.stack((closed, scene.holding), 1).float()
        # Scale the two state flags to compete with 32 unit-variance text features.
        h = self.context(torch.cat((z, 8 * state), 1))
        if self.fusion == "film":
            scale, shift = self.modulate(h).chunk(2, 1)
            mixed = sites * (1 + scale[:, None]) + shift[:, None]
        else:
            context = h[:, None].expand(-1, sites.shape[1], -1)
            mixed = self.mix(torch.cat((sites, context), 2))
        scores = self.score(mixed).squeeze(-1)
        scores = scores.masked_fill(scene.features.sum(-1) == 0, -torch.inf)
        return scores.softmax(1), h

    def forward(self, scene: Scene, text: Tensor) -> Tensor:
        z = self.project(text)
        sites = self.site(scene.features)
        closed = scene.closed
        if self.preview:
            # Reuse this network's attention with the lid treated as open.
            # How much of that distribution falls under the actual cover?
            preview, _ = self.attend(scene, z, sites, torch.zeros_like(closed))
            closed = closed * (preview * scene.features[:, :, -1]).sum(1)
        weights, h = self.attend(scene, z, sites, closed)
        xy = (weights.unsqueeze(-1) * scene.xy).sum(1)
        return torch.cat((xy, self.grip(h)), 1)


def sample(joint: bool) -> tuple[Tensor, Tensor]:
    # Uniform families in the atomic phase. Give each composite twice
    # the weight of an atomic family in joint training.
    families = (*JOINT, "place", "retrieve") if joint else ATOMIC
    index = torch.randint(len(families), (BATCH,))
    ids = torch.empty_like(index)
    for i, verb in enumerate(families):
        pool = TRAIN[verb]
        rows = index == i
        ids[rows] = pool[torch.randint(len(pool), (int(rows.sum()),))]
    return ids, torch.randint(len(SEEN), (BATCH,))


SIGMA = torch.tensor([0.105, 0.105, 0.3])


def pair(mean: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    noise = torch.randn_like(mean)
    delta = noise * SIGMA
    actions = (mean.detach()[:, None] + torch.stack((delta, -delta), 1)).clamp(-1, 1)
    hit, reward = contact(actions, target[:, None])
    score = (mean * (noise / SIGMA)).sum(1)
    return score, hit, reward


def gradient_loss(
    policy: Policy, vectors: Tensor, joint: bool, generic: bool
) -> tuple[Tensor, int]:
    ids, variants = sample(joint)
    desk = reset(ids)
    commands = ids.clone()
    if generic:
        # IID rows. Relabel half without perturbing the RNG sequence.
        commands[::2] = GENERIC[ids[::2]]
    text = vectors[commands, variants]
    first, hit, reward = pair(policy(desk.scene, text), desk.first)
    rows = torch.where(desk.two_moves & hit.any(1))[0]
    loss = first.new_zeros(())
    if len(rows):
        # Both signs reaching the correct first contact give the same
        # successor. Share the continuation sample across them.
        second, finished, local = pair(policy(desk.advance(rows), text[rows]), desk.second[rows])
        reward[rows] += 0.5 * hit[rows] * finished.float().mean(1, keepdim=True)
        weight = hit[rows].float().mean(1)
        loss = (second * (local[:, 1] - local[:, 0]) * weight).sum()
    total = loss + (first * (reward[:, 1] - reward[:, 0])).sum()
    return total / (2 * BATCH), 2 * (BATCH + len(rows))


@torch.inference_mode()
def rollout(policy: Policy, desk: Desk, text: Tensor):
    action = policy(desk.scene, text)
    first, _ = contact(action, desk.first)
    success = first.clone()
    rows = torch.where(first & desk.two_moves)[0]
    next_action = torch.zeros_like(action)
    if len(rows):
        next_action[rows] = policy(desk.advance(rows), text[rows])
        success[rows], _ = contact(next_action[rows], desk.second[rows])
    return action, first, next_action, success


def monitor(policy: Policy, vectors: Tensor) -> dict[str, float]:
    """Fixed, training-only probe. Does not consume the training RNG."""
    policy.eval()
    rates = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(602)
        for verb, pool in TRAIN.items():
            ids = pool.repeat_interleave(len(SEEN)).repeat(4)
            variants = torch.arange(len(SEEN)).repeat(len(ids) // len(SEEN))
            success = rollout(policy, reset(ids), vectors[ids, variants])[-1]
            rates[verb] = success.float().mean().item()
    policy.train()
    return rates


def train(setting: Setting, seed: int, vectors: Tensor, updates: int):
    torch.manual_seed(seed)
    policy = Policy(setting)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.003)
    unlock = None if setting.gated else 0
    history = []
    moves = 0
    for step in range(1, updates + 1):
        loss, count = gradient_loss(policy, vectors, unlock is not None, setting.generic)
        moves += count
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if step % CHECK == 0:
            rates = monitor(policy, vectors)
            atomic = sum(rates[v] for v in ATOMIC) / len(ATOMIC)
            if unlock is None and atomic >= GATE:
                unlock = step
            history.append(
                dict(
                    step=step,
                    moves=moves,
                    atomic=atomic,
                    joint=sum(rates.values()) / len(rates),
                    **rates,
                )
            )
    return policy.eval(), unlock, history
