"""Vary GAE decay and reward discount independently on paired wrist runs.

The baseline directory contains completed runs from wrist_spread. Reuse
their saved training configs, including the original starting checkpoint.
Do not continue the already trained baseline policy.
"""
import argparse
import json
from pathlib import Path

from research.eval_wrist import saved_config
from research.train_wrist import train


def settings(p, gamma, gae_lambda):
    if not p.gae_lambda < gae_lambda <= 1 or (gamma is not None and not p.gamma < gamma <= 1):
        raise ValueError("Supply higher gamma and lambda, each at most one")
    grid = {"baseline": (p.gamma, p.gae_lambda), "lambda": (p.gamma, gae_lambda)}
    if gamma is not None:
        grid.update(both=(gamma, gae_lambda), gamma=(gamma, p.gae_lambda))
    return grid


def run_dir(root, baseline, seed, name):
    return baseline/str(seed)/"adaptive-ar-6x" if name == "baseline" else root/str(seed)/name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--gamma", type=float, help="Omit to vary only GAE lambda")
    parser.add_argument("--gae-lambda", type=float, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be distinct")
    control = run_dir(args.out, args.baseline, args.seeds[0], "baseline")
    cfg = saved_config(control)
    w = cfg.wrist
    if w.reopen_batches or w.checker.transfer_batches or not w.gru or not w.episode_ticks:
        raise ValueError("Expected unassisted recurrent PPO with a training deadline")
    if (w.updates is None or not w.ppo.adaptive_spread or not w.ppo.noise_rho
            or w.ppo.init_spread_multiplier != 6):
        raise ValueError("Expected persistent 6× adaptive training with a fixed update budget")
    grid = settings(w.ppo, args.gamma, args.gae_lambda)
    for seed in args.seeds:
        base = run_dir(args.out, args.baseline, seed, "baseline")
        w.seed = seed
        if w != saved_config(base).wrist or not (base/"final.pt").is_file():
            raise ValueError(f"Missing or incompatible control for seed {seed}")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(baseline=str(args.baseline), seeds=args.seeds, settings=grid)
    (args.out/"grid.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for seed in args.seeds:
        w.seed = seed
        for name, (gamma, gae_lambda) in grid.items():
            if name == "baseline":
                continue
            w.ppo.gamma = gamma
            w.ppo.gae_lambda = gae_lambda
            run = run_dir(args.out, args.baseline, seed, name)
            print("Training", run, gamma, gae_lambda, flush=True)
            train(run, cfg)
