"""Audit what attracts bonuses on the same untrained drawer trajectories.

Set VISUAL_LIFT_PARENT to a global lift checkpoint directory. No policy
updates. Replay a fixed batch of noisy transfers repeatedly into each
curiosity model. Only after scoring, compare physical drawer motion to
stationary-drawer ticks with a similar amount of image motion. This is
descriptive and does not test whether an agent chooses to revisit a state.
"""
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
import torch

from src.policy.model import policy, policy_rgb
from src.policy.settings import config
from src.sim.env import LiftEnv, setup
from src.training.ppo import PPO
from src.training.visual_curiosity import METHODS, VisualCuriosity


class Probe(LiftEnv):
    def reset(self):
        super().reset()
        self.slides = [self.drawer.position.clone()]
        self.visible = [self.workspace.visible_pixels(self).clone()]

    def step(self, action):
        reward = super().step(action)
        self.slides.append(self.drawer.position.clone())
        self.visible.append(self.workspace.visible_pixels(self).clone())
        return reward


def matched_controls(motion, pulled, stationary):
    """Match one control per pull by nearest wrist RGB change, with replacement."""
    amounts, order = motion[stationary].sort()
    target = motion[pulled]
    right = torch.searchsorted(amounts, target).clamp(1, len(amounts)-1)
    left = right-1
    closest = torch.where(target-amounts[left] <= amounts[right]-target, left, right)
    return order[closest]


@pytest.mark.skipif("VISUAL_LIFT_PARENT" not in os.environ, reason="requires trained lift weights")
@torch.no_grad()
def test_visual_bonus():
    parent = Path(os.environ["VISUAL_LIFT_PARENT"])
    cfg = config(["recipe=curious", "lift.seed=825721", "lift.ppo.init_spread_multiplier=1.7"])
    w = cfg.lift
    setup(w.seed)
    env = Probe(cfg)
    net = policy(env)
    net.initialize(torch.load(parent/"final.pt", weights_only=True),
                   spread_multiplier=w.ppo.init_spread_multiplier)
    batch, _ = PPO(net, w.ppo).collect(env)
    rgb = batch["rgb"]
    last = policy_rgb(env.rgb, w.input_mode)
    images = rgb.view(env.limit, env.n, *rgb.shape[1:])
    commands = batch["action"].view(env.limit, env.n, -1)
    valid = batch["valid"].view(env.limit, env.n)
    del batch
    shift = torch.stack(env.slides).diff(dim=0)
    visibility = torch.stack(env.visible) > 0
    reveal = visibility[1:] & ~visibility[:-1].cummax(0).values
    motion = torch.cat((images, last[None])).diff(dim=0).abs().mean((2, 3, 4))
    eligible = valid.clone()
    eligible[:w.drawer.curiosity.horizon-1] = False
    pulled = (shift >= .001) & eligible
    stationary = (shift.abs() < .0001) & eligible
    reveal &= eligible
    assert pulled.any() and reveal.any() and stationary.sum() > 1
    controls = matched_controls(motion, pulled, stationary)
    comparison = motion[stationary][controls]
    stats = dict(seed=w.seed, worlds=env.n, pulled=int(pulled.sum()), reveal=int(reveal.sum()),
                 rgb_pull=float(motion[pulled].mean()), rgb_control=float(comparison.mean()))
    print("SAMPLE", json.dumps(stats))
    for method in METHODS:
        settings = w.drawer.curiosity
        settings.method = method
        model = VisualCuriosity(settings, net.logstd.device, w.seed)
        for visit in range(1, 12):
            bonus, raw = model.score(images, last, commands, valid)
            if visit in (1, 11):
                metrics = torch.stack([raw, bonus[pulled].mean(), bonus[stationary][controls].mean(),
                                       bonus[reveal].mean(), bonus[eligible].mean()])
                assert metrics.isfinite().all() and not bonus[~valid].any()
                record = dict(zip(("signal", "pull", "matched", "reveal", "all"), metrics.tolist()))
                print("PROBE", json.dumps(dict(method=method, visit=visit, **record)))


class FloorProbe(Probe):
    def reset(self):
        super().reset()
        self.floor_views = [self.floor_mask()]

    def floor_mask(self):
        # Only perturb effective pixels entirely occupied by the desk.
        side = self.w.size*self.w.hiwonder.samples
        floor = self.workspace.seg[..., 0].view(self.n, side, side) == self.floor
        return policy_rgb(floor.float().unsqueeze(-1), self.w.input_mode) == 1

    def step(self, action):
        reward = super().step(action)
        self.floor_views.append(self.floor_mask())
        return reward


@pytest.mark.skipif("VISUAL_LIFT_PARENT" not in os.environ, reason="requires trained lift weights")
def test_policy_bonus():
    """Compare four CNNs after the same 30 random-encoder PPO updates.

    Recolor only visible floor pixels, for one frame every 15 ticks. Score the
    same recorded rollout both ways. No altered frames enter training.
    """
    from src.policy.checkpoint import load_weights
    from src.policy.segmentation import Segmentation

    parent = Path(os.environ["VISUAL_LIFT_PARENT"])
    cfg = config(["recipe=drawer_visual", "lift.seed=31951"])
    w = cfg.lift
    setup(w.seed)
    env = LiftEnv(cfg)
    env.reset()
    net = policy(env)
    net.initialize(load_weights(parent/"final.pt"), spread_multiplier=w.ppo.init_spread_multiplier)
    decoder = Segmentation(net).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam([*net.parameters(), *decoder.parameters()], lr=w.ppo.lr, fused=True)
    scorers = {}
    for mode in ("random", "frozen", "live", "ema"):
        settings = deepcopy(w.drawer.curiosity)
        settings.visual.encoder = mode
        scorers[mode] = VisualCuriosity(settings, net.logstd.device, w.seed, net)
    learner = PPO(net, w.ppo, scorers["random"])
    for _ in range(30):
        batch, _ = learner.collect(env)
        learner.update(opt, batch, decoder, w.hiwonder.segmentation_weight)
        del batch
        scorers["ema"].wrist.sync()
    scorers["ema"].wrist.decay = None
    probe = FloorProbe(config(["recipe=drawer_visual", "lift.seed=825721"]))
    actor = policy(probe)
    actor.initialize(load_weights(parent/"final.pt"), spread_multiplier=w.ppo.init_spread_multiplier)
    for seed in (825721, 197441, 606019):
        setup(seed)
        batch, _ = PPO(actor, w.ppo).collect(probe)
        images = batch["rgb"].view(probe.limit, probe.n, net.rgb_size, net.rgb_size, 3)
        last = actor.prepare(probe.rgb)
        valid = batch["valid"].view(probe.limit, probe.n)
        actions = batch["action"].view(probe.limit, probe.n, -1)
        del batch
        shift = torch.stack(probe.slides).diff(dim=0)
        visible = torch.stack(probe.visible) > 0
        reveal = visible[1:] & ~visible[:-1].cummax(0).values & valid
        motion = torch.cat((images, last[None])).diff(dim=0).abs().mean((2, 3, 4))
        pulled = (shift >= .001) & valid
        stationary = (shift.abs() < .0001) & valid
        match = matched_controls(motion, pulled, stationary)
        floor = torch.stack(probe.floor_views)[:-1]
        floor[torch.arange(probe.limit) % 15 != 10] = False
        changed = torch.where(floor, images.new_tensor([.95, .04, .72]), images)
        flash = floor[1:].float().mean((2, 3, 4)) > .1
        flash = torch.cat([flash, torch.zeros_like(flash[:1])]) & stationary
        assert reveal.any() and flash.any()
        for mode, scorer in scorers.items():
            bonus, _ = scorer.score(images, last, actions, valid)
            disturbed, _ = scorer.score(changed, last, actions, valid)
            record = dict(seed=seed, mode=mode, pulls=int(pulled.sum()), reveals=int(reveal.sum()),
                          flashes=int(flash.sum()), pull=float(bonus[pulled].mean()),
                          matched=float(bonus[stationary][match].mean()), reveal=float(bonus[reveal].mean()),
                          floor_delta=float((disturbed-bonus)[flash].mean()), overall=float(bonus[valid].mean()))
            print("ENCODER", json.dumps(record), flush=True)
            assert bonus.isfinite().all() and disturbed.isfinite().all()
