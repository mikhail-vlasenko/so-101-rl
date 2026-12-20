"""TorchRL objectives for synchronized rollouts.

One TensorDict row is one raw action, before the simulator's clamp. Only
the memory module sees padded sequences. Score the live rows together so the CNN,
critic, PPO reductions and auxiliary supervision all see the same samples.
The policy stays a plain PyTorch module for imitation, checkpoints and eval.
"""
import math

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import ProbabilisticTensorDictModule
from torchrl.modules import IndependentNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value.functional import generalized_advantage_estimate

from src.visual_curiosity import VisualCuriosity


def reward_categories(reward, valid):
    """Below, near and above typical reward, independent of the reward scale."""
    median = reward[valid].median()
    spread = (reward[valid]-median).abs().median()
    delta = reward-median
    return 1+(delta > 2*spread).long()-(delta < -2*spread).long()


def residual_rewards(reward, valid, gamma, typical):
    """Subtract a time-only value prior without changing the episode ranking.

    The value of receiving the typical reward until the fixed horizon can
    dwarf differences between actions. The final live transition must refund
    the missing tail when an episode stops early, even with discounting.
    """
    powers = reward.new_full((len(reward),), gamma)
    powers[0] = 1.
    potential = typical*powers.cumprod(0).cumsum(0).flip(0)[:, None]
    next_value = nn.functional.pad((potential*valid)[1:], (0, 0, 0, 1))
    return (reward + gamma*next_value - potential).masked_fill(~valid, 0)


def targets(rew, val, valid, p, *, center_by_tick=False):
    """Time-major GAE with terminal deadlines and rollout-wide normalization."""
    done = torch.zeros_like(rew, dtype=torch.bool)
    done[-1] = True
    if valid is not None:
        done[:-1] = ~valid[1:]
        rew = rew.masked_fill(~valid, 0)
        val = val.masked_fill(~valid, 0)
    advantage, returns = generalized_advantage_estimate(
        p.gamma, p.gae_lambda, val, val.roll(-1, 0), rew, done, time_dim=0)
    if center_by_tick:
        # A newly initialized, clock-blind value function misses the strong
        # common effect of remaining time in a synchronized finite horizon.
        if valid is None:
            baseline = advantage.mean(1, keepdim=True)
        else:
            live = advantage.masked_fill(~valid, 0)
            baseline = live.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
        advantage = advantage-baseline
    samples = advantage if valid is None else advantage[valid]
    if samples.numel() < 2:
        raise ValueError("Advantage normalization requires at least two live ticks")
    return returns, (advantage-samples.mean())/(samples.std()+1e-8)


def action_params(mean, logstd, action, rho, worlds, positions=None):
    """Condition the Gaussian on the preceding raw action for AR(1) noise.

    Reconstruct the preceding standardized residual under the policy being
    scored, including its gradient. Every world has a live first tick with
    unit innovation variance, even after compacting variable-length prefixes.
    """
    scale = logstd.exp()
    if not rho:
        return mean, scale
    residual = (action-mean)/scale
    if positions is not None:
        live, total = positions
        residual = residual.new_zeros(total, residual.size(1)).index_copy(0, live, residual)
    previous = nn.functional.pad(residual[:-worlds], (0, 0, worlds, 0))
    if positions is not None:
        previous = previous[live]
    loc = mean + rho*scale*previous
    conditional = torch.cat((scale[:worlds], scale[worlds:]*math.sqrt(1-rho*rho)))
    return loc, conditional


def objective(critic, p):
    # The CNN and memory module run once outside the loss to share features with the
    # geometry head. Only the value operator has access to simulator state.
    actor = ProbabilisticTensorDictModule(
        in_keys=["loc", "scale"], out_keys=["action"], distribution_class=IndependentNormal,
        distribution_kwargs={"validate_args": False})
    loss = ClipPPOLoss(
        actor, ValueOperator(critic, in_keys=["critic"]), functional=False,
        clip_epsilon=p.clip, critic_coeff=p.value_weight, loss_critic_type="l2",
        entropy_coeff=p.entropy, normalize_advantage=False, log_explained_variance=False)
    loss.set_keys(sample_log_prob="action_log_prob")
    return loss.to(next(critic.parameters()).device)


def minibatches(batch, steps, p):
    count = len(batch)
    if count % p.batch or p.batch % steps:
        raise ValueError("PPO batches must partition the rollout and contain complete sequences")
    rows = torch.arange(count, device=batch.device).view(steps, -1)
    for _ in range(p.epochs):
        worlds = torch.randperm(count//steps, device=batch.device)
        for selected in worlds.split(p.batch//steps):
            index = rows[:, selected].flatten()
            positions = None
            if "valid" in batch:
                live = batch["valid"][index].nonzero().flatten()
                positions = live, index.numel()
                index = index[live]
            yield batch[index], positions


class Rehearsal:
    """Return-filtered imitation of this policy's own best trajectories.

    Rank by the environment return alone. Preserve complete sequences for
    recurrent replay. Only RGB, motor state and the issued action enter
    the auxiliary regression, with no critic or exploration gradients.
    """
    def __init__(self, cfg, steps, batch, device):
        if cfg.episodes < 1 or cfg.updates < 1 or batch % steps:
            raise ValueError("Invalid rehearsal settings")
        self.cfg = cfg
        self.steps = steps
        self.worlds = batch//steps
        self.archive = None
        self.generator = torch.Generator(device=device)

    @torch.no_grad()
    def remember(self, batch, scores):
        # Select before copying images. A full rollout can span several GB.
        keep = min(self.cfg.episodes, len(scores))
        top = scores.topk(keep).indices
        current = batch.select("rgb", "state", "action", "valid").view(self.steps, -1).transpose(0, 1)[top]
        current = current.contiguous()
        scores = scores[top]
        if self.archive is not None:
            scores = torch.cat((scores, self.scores))
            top = scores.topk(keep).indices
            current = torch.cat((current, self.archive))[top]
            scores = scores[top]
        self.archive = current
        self.scores = scores

    def update(self, net, opt, grad_clip):
        losses = []
        for _ in range(self.cfg.updates):
            order = torch.randperm(len(self.archive), device=self.archive.device, generator=self.generator)
            seq = self.archive[order[:self.worlds]].transpose(0, 1).flatten(0, 1)
            live = seq["valid"].nonzero().flatten()
            sample = seq[live]
            mean = net(sample["rgb"], sample["state"], steps=self.steps, positions=(live, len(seq)))[0]
            loss = nn.functional.mse_loss(mean, sample["action"].clamp(-1, 1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean(), self.scores.mean()


class PPO:
    def __init__(self, net, p, curiosity=None):
        self.net = net
        self.curiosity = curiosity
        self.p = p
        self.typical = None
        self.reward_head = None
        if p.predict_reward:
            if not net.sensors_only or not net.terminate or p.predict_reward < 0:
                raise ValueError("Reward prediction requires finite sensor-only PPO and a positive weight")
            with torch.random.fork_rng(devices=[]):
                self.reward_head = nn.Linear(net.correction.geometry[0].in_features, 3).to(net.logstd.device)
        self.loss_fn = objective(net.critic, p)
        self.rehearsal = None
        if p.rehearsal.updates:
            if not net.sensors_only:
                raise ValueError("Use the sensor-only recipe for rehearsal")
            self.rehearsal = Rehearsal(p.rehearsal, net.sequence, p.batch, net.logstd.device)

    @torch.no_grad()
    def collect(self, env):
        net = self.net
        env.reset()
        w = env.w
        images = torch.empty((env.limit, env.n, w.size, w.size, 3), device=net.logstd.device)
        data = []
        labels = []
        actor = net.episode()
        visual = isinstance(self.curiosity, VisualCuriosity)
        trace = [self.curiosity.snapshot(env)] if self.curiosity and not visual else []
        noise = None
        for frame in images:
            frame.copy_(env.rgb)
            if env.desk and w.hiwonder.segmentation_weight:
                labels.append(env.desk.labels)
            state, critic = env.observe()
            mean, logstd = actor.distribution(frame, state)
            if net.sensors_only:
                # Cache the pre-action observation at collection time. The
                # value objective must not train the policy's representation.
                critic = torch.cat((state, actor.hidden[-1]), 1)
            elif net.raw_critic:
                critic = env.raw_value_inputs(state)
            innovation = torch.randn_like(mean)
            if net.rho and noise is not None:
                noise = net.rho*noise + math.sqrt(1-net.rho**2)*innovation
            else:
                noise = innovation
            act = mean + noise*logstd.exp()
            val = net.critic(critic).squeeze(1)
            reward = env.step(act.masked_fill(env.success[:, None], 0) if env.terminate else act)
            if trace:
                trace.append(self.curiosity.snapshot(env))
            data.append((state, critic, act, mean, logstd, val, reward, env.grasp,
                         env.xyz[:, 2].clone(), env.success))
        env.check()
        state, critic, act, mean, logstd, val, rew, grip, z, won = map(torch.stack, zip(*data))
        valid = None
        if env.terminate:
            valid = torch.cat([torch.ones_like(won[:1]), ~won[:-1]])
            grip &= valid
            z.masked_fill_(~valid, 0)
            rew.masked_fill_(~valid, 0)
        training_reward = rew
        if self.curiosity:
            if visual:
                bonus, prediction_loss = self.curiosity.score(images, env.rgb, act, valid, w.input_mode)
            else:
                bonus, prediction_loss = self.curiosity.score(
                    state, act, torch.stack(trace), valid, env.drawer.threshold/env.drawer.travel)
            training_reward = rew + bonus
        if self.p.residual_value:
            if valid is None:
                raise ValueError("A residual value baseline needs a finite episode horizon")
            if self.typical is None:
                self.typical = rew[valid].median()
            training_reward = residual_rewards(training_reward, valid, self.p.gamma, self.typical)
        returns, advantage = targets(training_reward, val, valid, self.p,
                                     center_by_tick=self.p.center_by_tick)
        batch = TensorDict(dict(
            rgb=images, state=state, critic=critic, action=act,
            value_target=returns.unsqueeze(-1), advantage=advantage.unsqueeze(-1)),
            batch_size=rew.shape, device=rew.device).flatten(0, 1)
        batch["loc"], batch["scale"] = action_params(
            mean.flatten(0, 1), logstd.flatten(0, 1), batch["action"], net.rho, env.n)
        batch["action_log_prob"] = self.loss_fn.actor_network.get_dist(batch).log_prob(batch["action"])
        batch = batch.exclude("loc", "scale")
        if labels:
            batch["labels"] = torch.cat(labels)
        if self.reward_head is not None:
            classes = reward_categories(rew, valid)
            batch["reward_class"] = classes.flatten()
        metrics = torch.stack([rew.sum(0).mean(), grip.any(0).float().mean(),
                               ((z >= env.height) & grip).any(0).float().mean(),
                               won[-1].float().mean(), z.amax(0).mean()])
        if env.terminate:
            batch["valid"] = valid.flatten()
            metrics = torch.cat([metrics, torch.stack([valid.sum(), won[w.horizon-1].float().mean()])])
        if env.drawer:
            metrics = torch.cat([metrics, torch.stack([env.drawer.touched.float().mean(),
                env.drawer.opened.float().mean(), env.drawer.peak.mean()*1000])])
        if self.curiosity:
            metrics = torch.cat([metrics, torch.stack([bonus.sum(0).mean(), prediction_loss])])
        if self.rehearsal:
            self.rehearsal.remember(batch, rew.sum(0))
        return batch, metrics

    def update(self, opt, batch, decoder=None, weight=0.):
        net, p = self.net, self.p
        stats = []
        if self.reward_head is not None:
            classes = batch["reward_class"][batch["valid"]]
            counts = torch.bincount(classes, minlength=3).float()
            balance = counts.clamp_min(1).rsqrt()
        for sample, positions in minibatches(batch, net.sequence, p):
            rgb = sample["rgb"]
            mean, features, _, _, logstd = net(
                rgb, sample["state"], steps=net.sequence, positions=positions)
            sample["loc"], sample["scale"] = action_params(
                mean, logstd, sample["action"], net.rho, p.batch//net.sequence, positions)
            losses = self.loss_fn(sample)
            loss = losses["loss_objective"] + losses["loss_entropy"]
            if p.value_weight:
                loss = loss + losses["loss_critic"]
            geometry_loss = loss.new_zeros(())
            if net.correction is not None and p.geometry_weight:
                estimate = net.correction.geometry(features)
                geometry_loss = (estimate-sample["critic"][:, -8:]).square().mean()
                loss = loss + p.geometry_weight*geometry_loss
            segmentation_loss = loss.new_zeros(())
            if weight:
                segmentation_loss = decoder.loss(net, rgb, sample["labels"])
                loss = loss + weight*segmentation_loss
            if self.reward_head is not None:
                logits = self.reward_head(features)
                classification = nn.functional.cross_entropy(logits, sample["reward_class"], weight=balance)
                loss = loss + p.predict_reward*classification
            with torch.no_grad():
                # Keep the nonnegative KL estimator used by historical audits.
                dist = self.loss_fn.actor_network.get_dist(sample)
                log_ratio = dist.log_prob(sample["action"])-sample["action_log_prob"]
                kl = (log_ratio.expm1()-log_ratio).mean()
                stats.append(torch.stack([loss, logstd.exp().mean(), kl, geometry_loss, segmentation_loss]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
            opt.step()
        result = torch.stack(stats).mean(0)
        if self.rehearsal:
            extra = self.rehearsal.update(net, opt, p.grad_clip)
            result = torch.cat((result, torch.stack(extra)))
        return result
