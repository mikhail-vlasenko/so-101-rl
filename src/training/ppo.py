"""TorchRL objectives for synchronized rollouts.

One TensorDict row is one raw action, before the simulator's clamp. Only
the memory module sees padded sequences. Score the live rows together so the CNN,
critic, PPO reductions and auxiliary supervision all see the same samples.
The policy stays a plain PyTorch module for checkpoints and eval.
"""
import math

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import ProbabilisticTensorDictModule
from torchrl.modules import IndependentNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value.functional import generalized_advantage_estimate

from src.metrics.episodes import Episodes, first_event
from src.training.curiosity import GatedBNRND
from src.training.visual_curiosity import VisualCuriosity


def marginal_kl(old_mean, old_logstd, mean, logstd):
    """Exact per-tick Gaussian KL summed over action dims, independent of AR(1) rho."""
    old_var = (2*old_logstd).exp()
    new_var = (2*logstd).exp()
    return (logstd - old_logstd + (old_var + (old_mean-mean).square())/(2*new_var) - .5).sum(-1).mean()


def _center_by_tick(advantage, valid):
    if valid is None:
        baseline = advantage.mean(1, keepdim=True)
    else:
        live = advantage.masked_fill(~valid, 0)
        baseline = live.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
    return advantage-baseline


def targets(rew, val, valid, p, *, center_by_tick=False, groups=None,
            next_val=None, terminal=None):
    """Time-major GAE bootstrapping timeouts from next_val while zeroing true terminals."""
    done = torch.zeros_like(rew, dtype=torch.bool)
    done[-1] = True
    if valid is not None:
        done[:-1] = ~valid[1:]
        rew = rew.masked_fill(~valid, 0)
        val = val.masked_fill(~valid, 0)
    if next_val is None:
        next_value = val.roll(-1, 0)
        terminated = done
    else:
        terminated = torch.zeros_like(done)
        if valid is not None:
            terminated[:-1] = ~valid[1:]
            terminated[-1] = ~valid[-1]
        if terminal is not None:
            terminated[-1] |= terminal
        bootstrap = next_val.masked_fill(terminated[-1], 0)
        next_value = torch.cat((val[1:], bootstrap.unsqueeze(0)), 0)
    advantage, returns = generalized_advantage_estimate(
        p.gamma, p.gae_lambda, val, next_value, rew, done,
        terminated=terminated, time_dim=0)
    if groups is not None:
        if groups.shape == (rew.size(1),):
            groups = groups.expand_as(rew)
        if groups.shape != rew.shape:
            raise ValueError("Advantage groups must match the rollout world count and ticks")
        global_samples = advantage if valid is None else advantage[valid]
        if global_samples.numel() < 2:
            raise ValueError("Advantage normalization requires at least two live ticks")
        global_mean, global_std = global_samples.mean(), global_samples.std() + 1e-8
        normalized = torch.zeros_like(advantage)
        for group in groups.unique():
            mask = groups == group
            if valid is not None:
                mask &= valid
            group_adv = _center_by_tick(advantage, mask) if center_by_tick else advantage
            samples = group_adv[mask]
            if samples.numel() < 2:
                normalized[mask] = (samples - global_mean) / global_std
            else:
                normalized[mask] = (samples - samples.mean()) / (samples.std() + 1e-8)
        return returns, normalized
    if center_by_tick:
        # A newly initialized, clock-blind value function misses the strong
        # common effect of remaining time in a synchronized finite horizon.
        advantage = _center_by_tick(advantage, valid)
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
        keys = ("rgb", "state", "action", "valid") if "valid" in batch else ("rgb", "state", "action")
        current = batch.select(*keys).view(self.steps, -1).transpose(0, 1)[top]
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
            positions = None
            sample = seq
            if "valid" in seq:
                live = seq["valid"].nonzero().flatten()
                positions = live, len(seq)
                sample = seq[live]
            mean = net.forward_prepared(
                sample["rgb"], sample["state"], steps=self.steps, positions=positions)[0]
            loss = nn.functional.mse_loss(mean, sample["action"].clamp(-1, 1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean(), self.scores.mean()


class PPO:
    def __init__(self, net, p, curiosity=None, *, memory_weight=0.):
        self.net = net
        self.memory_weight = memory_weight
        self.curiosity = curiosity
        self.p = p
        self.loss_fn = objective(net.critic, p)
        self.rehearsal = None
        if p.rehearsal.updates:
            self.rehearsal = Rehearsal(p.rehearsal, net.sequence, p.batch, net.logstd.device)

    @torch.no_grad()
    def collect(self, env):
        net = self.net
        env.reset()
        w = env.w
        # Save exactly the frames used for sampling, before channel packing.
        images = env.rgb.new_empty((env.limit, env.n, net.rgb_size, net.rgb_size, 3))
        data = []
        episodes = Episodes()
        labels = []
        memory_labels = []
        done_targets = []
        commands = []
        actor = net.episode()
        visual = isinstance(self.curiosity, VisualCuriosity)
        rnd_gated = isinstance(self.curiosity, GatedBNRND)
        trace = [self.curiosity.snapshot(env)] if self.curiosity and not visual and not rnd_gated else []
        rnd_trace = []
        noise = None
        for frame in images:
            frame.copy_(net.prepare(env.rgb))
            if env.desk and w.hiwonder.segmentation_weight:
                labels.append(env.desk.labels)
            elif "sort" in w and env.sort.masks is not None:
                labels.append(env.sort.masks.labels(env.workspace.seg))
            if env.sort:
                # A handoff changes the next observation. Credit this action to
                # the command group that generated it, keeping GAE and memory intact.
                commands.append(env.sort.group)
            state, critic = env.observe()
            done_truth = env.done_target if net.done is not None else None
            mean, logstd = actor.distribution_prepared(frame, state)
            if self.memory_weight:
                memory_labels.append(env.machine.memory_labels())
            if net.done is not None:
                done_targets.append(done_truth.clone())
            if net.sensors_only:
                # Cache the pre-action observation at collection time. The
                # value objective must not train the policy's representation.
                critic = torch.cat((state, actor.hidden[-1]), 1)
            innovation = torch.randn_like(mean)
            if net.rho and noise is not None:
                noise = net.rho*noise + math.sqrt(1-net.rho**2)*innovation
            else:
                noise = innovation
            act = mean + noise*logstd.exp()
            val = net.critic(critic).squeeze(1)
            reward = env.step(act.masked_fill(env.done[:, None], 0) if env.terminate else act)
            if trace:
                trace.append(self.curiosity.snapshot(env))
            if rnd_gated:
                rnd_trace.append(env.physics_state())
            episodes.record(env, act,
                            done_prob=actor.done_prob if net.done is not None else None,
                            done_truth=done_truth)
            data.append((state, critic, act, mean, logstd, val, reward, env.success, env.done))
        env.check()
        final_state, final_critic = env.observe()
        if net.sensors_only:
            actor.distribution_prepared(net.prepare(env.rgb), final_state)
            final_critic = torch.cat((final_state, actor.hidden[-1]), 1)
        final_val = net.critic(final_critic).squeeze(1)
        state, critic, act, mean, logstd, val, rew, won, done = map(torch.stack, zip(*data))
        valid = None
        if env.terminate:
            valid = torch.cat([torch.ones_like(done[:1]), ~done[:-1]])
            rew.masked_fill_(~valid, 0)
        groups = torch.stack(commands) if commands else None
        training_reward = rew
        curiosity_gate = None
        if self.curiosity:
            if visual:
                bonus, prediction_loss = self.curiosity.score(
                    images, net.prepare(env.rgb), act, valid)
            elif rnd_gated:
                bonus, prediction_loss, curiosity_gate = self.curiosity.score(
                    torch.stack(rnd_trace), valid, groups=groups)
            else:
                bonus, prediction_loss = self.curiosity.score(
                    state, act, torch.stack(trace), valid, env.drawer.threshold/env.drawer.travel)
            training_reward = rew + bonus
        terminal = done[-1] if env.terminate else None
        returns, advantage = targets(training_reward, val, valid, self.p,
                                     center_by_tick=self.p.center_by_tick, groups=groups,
                                     next_val=final_val, terminal=terminal)
        batch = TensorDict(dict(
            rgb=images, state=state, critic=critic, action=act,
            old_mean=mean, old_logstd=logstd,
            value_target=returns.unsqueeze(-1), advantage=advantage.unsqueeze(-1)),
            batch_size=rew.shape, device=rew.device).flatten(0, 1)
        batch["loc"], batch["scale"] = action_params(
            mean.flatten(0, 1), logstd.flatten(0, 1), batch["action"], net.rho, env.n)
        batch["action_log_prob"] = self.loss_fn.actor_network.get_dist(batch).log_prob(batch["action"])
        batch = batch.exclude("loc", "scale")
        if labels:
            batch["labels"] = torch.cat(labels)
        if self.memory_weight:
            batch["memory_labels"] = torch.cat(memory_labels)
        if done_targets:
            batch["done_target"] = torch.stack(done_targets).flatten()
        metrics = episodes.score(env, first_event(won), first_event(done), env.limit)
        if rnd_gated:
            self.curiosity.observe_success(
                metrics["success"],
                wins=won[-1] if env.sort else None,
                groups=env.sort.group if env.sort else None,
            )
        rewards = rew.sum(0)
        if env.machine:
            main = ~env.machine.rehearsal
            metrics["return"] = (rewards*main).sum()/main.sum()
        else:
            metrics["return"] = rewards.mean()
        if env.terminate:
            batch["valid"] = valid.flatten()
            metrics["active_steps"] = valid.sum()
        if self.p.value_weight:
            values = val if valid is None else val[valid]
            targets_live = returns if valid is None else returns[valid]
            variance = targets_live.var()
            metrics["explained_variance"] = 1-(targets_live-values).var()/variance.clamp_min(1e-12)
        if env.drawer:
            metrics.update(handle_touch=env.drawer.touched.float().mean(),
                           drawer_open=env.drawer.opened.float().mean(),
                           drawer_peak_mm=env.drawer.peak.mean()*1000)
        if self.curiosity:
            metrics["bonus"] = bonus.sum(0).mean()
            metrics["visual_signal" if visual else "prediction_loss"] = prediction_loss
            if curiosity_gate is not None:
                metrics["curiosity_gate"] = curiosity_gate
        if self.rehearsal:
            self.rehearsal.remember(batch, rew.sum(0))
        return batch, metrics

    def update(self, opt, batch, decoder=None, weight=0.):
        net, p = self.net, self.p
        critic_params = list(net.critic.parameters())
        critic_ids = {id(param) for param in critic_params}
        policy_params = [param for param in net.parameters() if id(param) not in critic_ids]
        if decoder is not None and weight:
            policy_params.extend(decoder.parameters())
        stats = []
        kls = []
        marginal_kls = []
        for step, (sample, positions) in enumerate(minibatches(batch, net.sequence, p)):
            mean, recurrent, visual, _, logstd, logits = net.forward_prepared(
                sample["rgb"], sample["state"], steps=net.sequence, positions=positions,
                decoder=decoder if weight else None)
            sample["loc"], sample["scale"] = action_params(
                mean, logstd, sample["action"], net.rho, p.batch//net.sequence, positions)
            losses = self.loss_fn(sample)
            loss = losses["loss_objective"] + losses["loss_entropy"]
            row = {"policy_loss": losses["loss_objective"].detach()}
            if p.value_weight:
                loss = loss + losses["loss_critic"]
                row["value_loss"] = losses["loss_critic"].detach()
            if net.geometry is not None and p.geometry_weight:
                geometry_loss = (net.geometry(visual)-sample["critic"][:, -8:]).square().mean()
                loss = loss + p.geometry_weight*geometry_loss
                row["geometry_loss"] = geometry_loss.detach()
            if weight:
                segmentation_loss = decoder.loss(logits, sample["labels"])
                loss = loss + weight*segmentation_loss
                row["segmentation_loss"] = segmentation_loss.detach()
            if self.memory_weight:
                target = sample["memory_labels"]
                memory_loss = nn.functional.mse_loss(recurrent[:, :target.size(1)], target)
                loss = loss + self.memory_weight*memory_loss
                row["memory_loss"] = memory_loss.detach()
            if net.done is not None and p.done_weight:
                done_loss = nn.functional.binary_cross_entropy_with_logits(
                    net.done_logit(recurrent, sample["state"]), sample["done_target"].float())
                loss = loss + p.done_weight*done_loss
                row["done_loss"] = done_loss.detach()
            with torch.no_grad():
                # Log both the nonnegative conditional KL estimator (used by PPO's
                # AR(1) ratio) and exact per-tick marginal Gaussian KL.
                dist = self.loss_fn.actor_network.get_dist(sample)
                log_ratio = dist.log_prob(sample["action"])-sample["action_log_prob"]
                kl = (log_ratio.expm1()-log_ratio).mean()
                mkl = marginal_kl(sample["old_mean"], sample["old_logstd"], mean, logstd)
            row.update(loss=loss.detach(), std=logstd.detach().exp().mean(), kl=kl,
                       marginal_kl=mkl, entropy=losses["entropy"].detach().mean(),
                       clip_fraction=losses["clip_fraction"].detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Clip actor/encoder and critic separately so large return-scale
            # value gradients do not scale down policy updates.
            row["gradient_norm"] = nn.utils.clip_grad_norm_(policy_params, p.grad_clip)
            if p.value_weight:
                nn.utils.clip_grad_norm_(critic_params, p.grad_clip)
            stats.append(torch.stack(tuple(row.values())))
            opt.step()
            if step > 0:
                kls.append(kl)
                marginal_kls.append(mkl)
        result = dict(zip(row, torch.stack(stats).mean(0), strict=True))
        if kls:
            result["kl"] = torch.stack(kls).mean()
            result["marginal_kl"] = torch.stack(marginal_kls).mean()
        if self.rehearsal:
            result["imitation_mse"], result["archive_return"] = self.rehearsal.update(net, opt, p.grad_clip)
        return result
