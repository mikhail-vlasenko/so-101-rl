"""Cross-entropy search over the six actor output gains and biases.

All candidates in a generation see matched randomized starts. Change
the starts between generations, keeping selection and test seeds separate.
Changes are folded into the final linear layer before tanh, so the saved
weights work with the same bounded actions and servo profile as PPO.
"""
import json
from time import perf_counter

import numpy as np
from omegaconf import OmegaConf
import torch

from research.eval_wrist import report, rollout
from research.train_wrist import arguments, policy, setup
from research.wrist import Wrist, config


def score(row, r):
    return (row["success"] + r.first*row["first"] + r.retained*row["final"]
            - r.drop_cost*row["drop"] - r.table_cost*row["floor"]
            - r.slide_cost_per_m*row["slide_mm"]/1000)


@torch.no_grad()
def apply_head(layer, weight, bias, candidate):
    gain, shift = torch.as_tensor(candidate, device=weight.device, dtype=weight.dtype).chunk(2)
    layer.weight.copy_(weight * gain.exp()[:, None])
    layer.bias.copy_(bias * gain.exp() + shift)


def refine(out, cfg):
    w, r = cfg.wrist, cfg.wrist.refine
    if w.init_checkpoint is None or w.start != "workspace":
        raise ValueError("Set wrist.init_checkpoint to a trained workspace policy")
    assert 1 < r.elites < r.population and r.generations > 0
    assert not w.seed <= w.eval_seed < w.seed+r.generations
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(w, out/"config.yaml", resolve=True)
    setup(w.seed)
    rng = np.random.default_rng(w.seed)
    # Use the substep audit during search, with a separate training pose bank.
    w.eval_seed = w.seed
    env = Wrist(cfg, evaluation=True)
    env.reset()
    net = policy(env).eval()
    net.load_state_dict(torch.load(w.init_checkpoint, weights_only=True))
    torch.save(net.state_dict(), out/"initial.pt")
    layer = net.actor[-2]
    weight = layer.weight.detach().clone()
    bias = layer.bias.detach().clone()
    center = np.r_[np.log(r.gain_start), np.zeros(env.model.nu)]
    width = np.repeat([r.log_gain_sigma, r.bias_sigma], env.model.nu)
    sigma = width.copy()
    winner = np.zeros_like(center)
    start = perf_counter()
    with (out/"train.jsonl").open("w") as log:
        for i in range(r.generations):
            w.eval_seed = w.seed+i
            candidates = rng.normal(center, sigma, size=(r.population, len(center)))
            candidates[0] = winner
            candidates[1] = center
            scores, metrics = [], []
            for candidate in candidates:
                apply_head(layer, weight, bias, candidate)
                data = rollout(env, net, "live", False)
                metrics.append(report(data, slice(None)))
                scores.append(score(metrics[-1], r))
            order = np.argsort(scores)[::-1]
            winner = candidates[order[0]].copy()
            elite = candidates[order[:r.elites]]
            center = elite.mean(0)
            sigma = np.maximum(elite.std(0), width*r.sigma_floor)
            apply_head(layer, weight, bias, winner)
            torch.save(net.state_dict(), out/f"step{i+1}.pt")
            row = dict(iteration=i+1, seconds=perf_counter()-start,
                       steps=(i+1)*w.worlds*w.horizon*r.population,
                       params=winner.tolist(), score=scores[order[0]],
                       metrics=metrics[order[0]])
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(i+1, row["seconds"], row["score"], row["metrics"], flush=True)
    torch.save(net.state_dict(), out/"final.pt")


if __name__ == "__main__":
    args = arguments()
    refine(args.run, config(args.overrides))
