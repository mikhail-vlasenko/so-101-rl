"""TorchRL objectives for synchronized rollouts.

One TensorDict row is one raw action, before the simulator's clamp. Only
the memory module sees padded sequences. Score the live rows together so the CNN,
critic, PPO reductions and auxiliary supervision all see the same samples.
The policy stays a plain PyTorch module for checkpoints and eval.
"""
import copy
import math

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import ProbabilisticTensorDictModule
from torchrl.modules import IndependentNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value.functional import generalized_advantage_estimate, reward2go

from src.metrics.episodes import Episodes, first_event
from src.training.visual_curiosity import VisualCuriosity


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


def reference_kl(reference, sample, positions):
    """KL(current || transfer) on the same histories, including correlated noise."""
    with torch.no_grad():
        mean, _, _, _, logstd, _, _ = reference.forward_prepared(
            sample["rgb"], sample["state"], steps=reference.sequence, positions=positions)
        total = len(sample) if positions is None else positions[1]
        loc, scale = action_params(mean, logstd, sample["action"], reference.rho,
                                   total//reference.sequence, positions)
    ratio = sample["scale"]/scale
    delta = (sample["loc"]-loc)/scale
    return (.5*(ratio.square()+delta.square()-1)-ratio.log()).sum(1).mean()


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
            mean = net.forward_prepared(
                sample["rgb"], sample["state"], steps=self.steps, positions=(live, len(seq)))[0]
            loss = nn.functional.mse_loss(mean, sample["action"].clamp(-1, 1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean(), self.scores.mean()


class SuccessMemory:
    """FIFO of successful complete sequences. Take one extra step after PPO.

    For the actor, weight log likelihood by positive Monte Carlo advantage,
    with no gradient on the width. The critic control fits those same returns.
    Only physical wins enter the archive. Match the reward used by the
    value function, including any intrinsic bonus at collection time.
    """
    def __init__(self, mode, gamma, capacity, seed):
        if mode not in ("actor", "critic"):
            raise ValueError(mode)
        if capacity < 1:
            raise ValueError("Success replay needs positive capacity")
        self.mode = mode
        self.gamma = gamma
        self.capacity = capacity
        self.data = None
        self.generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def remember(self, batch, reward, wins):
        # Select before copying images, including when every world wins.
        selected = wins.nonzero().flatten()[-self.capacity:]
        if not len(selected):
            return
        fields = batch.select("state", "rgb", "action", "critic", "valid")
        rows = fields.view(reward.shape).transpose(0, 1)[selected].contiguous()
        live_reward = reward[:, selected].T.masked_fill(~rows["valid"], 0).contiguous()
        rows["mc"] = reward2go(live_reward, torch.zeros_like(rows["valid"]), self.gamma, time_dim=1)
        keep = self.capacity-len(rows)
        self.data = rows if not keep or self.data is None else torch.cat((self.data[-keep:], rows))

    def update(self, net, opt, p):
        ids = torch.randperm(len(self.data), generator=self.generator)[:p.batch//net.sequence]
        seq = self.data[ids.to(self.data.device)].transpose(0, 1).flatten(0, 1)
        live = seq["valid"].nonzero().flatten()
        sample = seq[live]
        value = net.critic(sample["critic"]).flatten()
        gap = sample["mc"]-value
        if self.mode == "critic":
            loss = gap.square().mean()
        else:
            positions = live, len(seq)
            mean, _, _, _, logstd, _, _ = net.forward_prepared(
                sample["rgb"], sample["state"], steps=net.sequence, positions=positions)
            loc, scale = action_params(mean, logstd.detach(), sample["action"], net.rho, len(ids), positions)
            weight = gap.detach().clamp_min(0)
            if not weight.any():
                return weight.new_zeros(())
            nll = .5*((sample["action"]-loc)/scale).square().sum(1)
            loss = (weight*nll).sum()/weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
        opt.step()
        return loss.detach()


class PPO:
    def __init__(self, net, p, curiosity=None, *, memory_weight=0., parent_kl=0., success_memory=None):
        self.net = net
        self.memory_weight = memory_weight
        self.parent = copy.deepcopy(net).requires_grad_(False) if parent_kl else None
        if self.parent is not None and self.parent.gru is not None:
            self.parent.gru.flatten_parameters()
        self.parent_kl = parent_kl
        self.curiosity = curiosity
        self.p = p
        self.loss_fn = objective(net.critic, p)
        self.success_memory = success_memory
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
        if self.success_memory is not None:
            self.success_memory.remember(batch, training_reward, won[-1])
        if self.rehearsal:
            self.rehearsal.remember(batch, rew.sum(0))
        return batch, metrics

    def update(self, opt, batch, decoder=None, weight=0.):
        net, p = self.net, self.p
        stats = []
        for sample, positions in minibatches(batch, net.sequence, p):
            mean, features, _, _, logstd, recurrent, logits = net.forward_prepared(
                sample["rgb"], sample["state"], steps=net.sequence, positions=positions,
                decoder=decoder if weight else None)
            sample["loc"], sample["scale"] = action_params(
                mean, logstd, sample["action"], net.rho, p.batch//net.sequence, positions)
            losses = self.loss_fn(sample)
            loss = losses["loss_objective"] + losses["loss_entropy"]
            row = {"policy_loss": losses["loss_objective"].detach()}
            if self.parent is not None:
                divergence = reference_kl(self.parent, sample, positions)
                loss = loss + self.parent_kl*divergence
                row["parent_kl"] = divergence.detach()
            if p.value_weight:
                loss = loss + losses["loss_critic"]
                row["value_loss"] = losses["loss_critic"].detach()
            if net.correction is not None and p.geometry_weight:
                estimate = net.correction.geometry(features)
                geometry_loss = (estimate-sample["critic"][:, -8:]).square().mean()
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
                # Keep the nonnegative KL estimator used by historical audits.
                dist = self.loss_fn.actor_network.get_dist(sample)
                log_ratio = dist.log_prob(sample["action"])-sample["action_log_prob"]
                kl = (log_ratio.expm1()-log_ratio).mean()
                row.update(loss=loss.detach(), std=logstd.exp().mean(), kl=kl,
                           entropy=losses["entropy"].mean(), clip_fraction=losses["clip_fraction"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            row["gradient_norm"] = nn.utils.clip_grad_norm_(net.parameters(), p.grad_clip)
            stats.append(torch.stack(tuple(row.values())))
            opt.step()
        result = dict(zip(row, torch.stack(stats).mean(0), strict=True))
        if self.success_memory is not None:
            replay = self.success_memory
            size = 0 if replay.data is None else len(replay.data)
            result["replay_episodes"] = net.logstd.new_tensor(size)
            if size:
                result["replay_loss"] = replay.update(net, opt, p)
        if self.rehearsal:
            result["imitation_mse"], result["archive_return"] = self.rehearsal.update(net, opt, p.grad_clip)
        return result
