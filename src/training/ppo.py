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
from src.training.visual_curiosity import VisualCuriosity


def marginal_kl(old_mean, old_logstd, mean, logstd):
    """Exact per-tick Gaussian KL summed over action dims, independent of AR(1) rho."""
    old_var = (2*old_logstd).exp()
    new_var = (2*logstd).exp()
    return (logstd - old_logstd + (old_var + (old_mean-mean).square())/(2*new_var) - .5).sum(-1).mean()


def adapt_lr(lr, kl, p, *, stopped=False):
    """Adjust Adam LR from post-step KL without coupling to wall-clock time."""
    if stopped or (kl is not None and kl > 2*p.desired_kl):
        return max(p.min_lr, lr/p.kl_factor)
    if kl is not None and kl < .5*p.desired_kl:
        return min(p.max_lr, lr*p.kl_factor)
    return lr


def _center_by_tick(advantage, valid):
    if valid is None:
        baseline = advantage.mean(1, keepdim=True)
    else:
        live = advantage.masked_fill(~valid, 0)
        baseline = live.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
    return advantage-baseline


def targets(rew, val, valid, p, *, center_by_tick=False, groups=None):
    """Time-major GAE with terminal deadlines and rollout- or task-wide normalization."""
    done = torch.zeros_like(rew, dtype=torch.bool)
    done[-1] = True
    if valid is not None:
        done[:-1] = ~valid[1:]
        rew = rew.masked_fill(~valid, 0)
        val = val.masked_fill(~valid, 0)
    advantage, returns = generalized_advantage_estimate(
        p.gamma, p.gae_lambda, val, val.roll(-1, 0), rew, done, time_dim=0)
    if groups is not None:
        if groups.ndim != 1 or groups.size(0) != rew.size(1):
            raise ValueError("Advantage groups must match the rollout world count")
        normalized = torch.zeros_like(advantage)
        for group in groups.unique():
            worlds = groups == group
            group_adv = advantage[:, worlds]
            group_valid = None if valid is None else valid[:, worlds]
            if center_by_tick:
                # A newly initialized, clock-blind value function misses the strong
                # common effect of remaining time in a synchronized finite horizon.
                group_adv = _center_by_tick(group_adv, group_valid)
            samples = group_adv if group_valid is None else group_adv[group_valid]
            if samples.numel() < 2:
                raise ValueError("Advantage normalization requires at least two live ticks")
            scaled = (group_adv-samples.mean())/(samples.std()+1e-8)
            if group_valid is not None:
                scaled = scaled.masked_fill(~group_valid, 0)
            normalized[:, worlds] = scaled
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
        if (not 0 < p.min_lr <= p.lr <= p.max_lr
                or not 0 < p.desired_kl < p.kl_stop or p.kl_factor <= 1):
            raise ValueError("Invalid KL-adaptive PPO learning-rate settings")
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
        actor = net.episode()
        visual = isinstance(self.curiosity, VisualCuriosity)
        trace = [self.curiosity.snapshot(env)] if self.curiosity and not visual else []
        noise = None
        for frame in images:
            frame.copy_(net.prepare(env.rgb))
            if env.desk and w.hiwonder.segmentation_weight:
                labels.append(env.desk.labels)
            elif "sort" in w and env.sort.masks is not None:
                labels.append(env.sort.masks.labels(env.workspace.seg))
            state, critic = env.observe()
            mean, logstd = actor.distribution_prepared(frame, state)
            if self.memory_weight:
                memory_labels.append(env.machine.memory_labels())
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
            episodes.record(env, act)
            data.append((state, critic, act, mean, logstd, val, reward, env.success, env.done))
        env.check()
        state, critic, act, mean, logstd, val, rew, won, done = map(torch.stack, zip(*data))
        valid = None
        if env.terminate:
            valid = torch.cat([torch.ones_like(done[:1]), ~done[:-1]])
            rew.masked_fill_(~valid, 0)
        training_reward = rew
        if self.curiosity:
            if visual:
                bonus, prediction_loss = self.curiosity.score(
                    images, net.prepare(env.rgb), act, valid)
            else:
                bonus, prediction_loss = self.curiosity.score(
                    state, act, torch.stack(trace), valid, env.drawer.threshold/env.drawer.travel)
            training_reward = rew + bonus
        groups = env.sort.goal if env.sort else None
        returns, advantage = targets(training_reward, val, valid, self.p,
                                     center_by_tick=self.p.center_by_tick, groups=groups)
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
        metrics = episodes.score(env, first_event(won), first_event(done), env.limit)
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
        batches_per_epoch = len(batch) // p.batch
        stats = []
        kls = []
        marginal_kls = []
        epoch_kls = []
        stopped = False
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
            with torch.no_grad():
                # Keep the nonnegative conditional KL estimator for historical audits,
                # and drive KL-adaptive LR / early stopping from exact marginal KL so
                # targets do not shrink by (1 - rho^2) under AR(1) exploration.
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
                epoch_kls.append(mkl)
            if (step + 1) % batches_per_epoch == 0:
                if epoch_kls and torch.stack(epoch_kls).mean().item() > p.kl_stop:
                    stopped = True
                    break
                epoch_kls = []
        result = dict(zip(row, torch.stack(stats).mean(0), strict=True))
        effective_kl = None
        if kls:
            result["kl"] = torch.stack(kls).mean()
            mean_mkl = torch.stack(marginal_kls).mean()
            result["marginal_kl"] = mean_mkl
            effective_kl = mean_mkl.item()
        result["kl_stopped"] = torch.tensor(float(stopped), device=net.logstd.device)
        if self.rehearsal:
            result["imitation_mse"], result["archive_return"] = self.rehearsal.update(net, opt, p.grad_clip)
        opt.param_groups[0]["lr"] = adapt_lr(
            opt.param_groups[0]["lr"], effective_kl, p, stopped=stopped)
        return result
