"""Paired recurrent PPO continuations from a single pre-demonstration checkpoint."""
import argparse
from pathlib import Path

from research.eval_wrist import saved_config
from research.train_wrist import train


def conditions(rho):
    if not 0 < rho < 1:
        raise ValueError("Supply the nonzero AR coefficient for the persistent arms")
    return {"adaptive": (True, 0.), "adaptive-ar": (True, rho),
            "global": (False, 0.), "global-ar": (False, rho)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="gru-ten directory with initial.pt")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--rho", type=float, required=True)
    args = parser.parse_args()
    cfg = saved_config(args.parent)
    w = cfg.wrist
    if w.reopen_batches or w.checker.transfer_batches or not w.gru or not w.episode_ticks:
        raise ValueError("Expected unassisted recurrent PPO with a training deadline")
    w.init_checkpoint = str(args.parent/"initial.pt")
    w.worlds = args.worlds
    w.updates = args.updates
    for seed in args.seeds:
        w.seed = seed
        for name, (adaptive, rho) in conditions(args.rho).items():
            w.ppo.adaptive_spread = adaptive
            w.ppo.noise_rho = rho
            run = args.out/str(seed)/name
            print("Training", run, flush=True)
            train(run, cfg)
