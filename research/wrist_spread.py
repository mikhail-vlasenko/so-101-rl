"""Paired recurrent PPO continuations from a single pre-demonstration checkpoint."""
import argparse
from pathlib import Path

from research.eval_wrist import saved_config
from research.train_wrist import train


def conditions(rho, multipliers=()):
    if not 0 < rho < 1:
        raise ValueError("Supply the nonzero AR coefficient for the persistent arms")
    if multipliers:
        if min(multipliers) < 1 or len(set(multipliers)) != len(multipliers):
            raise ValueError("Specify distinct positive integer spread multipliers")
        return {f"{kind}-ar-{m}x": (kind == "adaptive", rho, m)
                for m in multipliers for kind in ("adaptive", "global")}
    return {"adaptive": (True, 0., 1), "adaptive-ar": (True, rho, 1),
            "global": (False, 0., 1), "global-ar": (False, rho, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="gru-ten directory with initial.pt")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--rho", type=float, required=True)
    parser.add_argument("--initial-spreads", type=int, nargs="+", default=(),
                        help="Compare persistent training at these initial spread multipliers")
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
        for name, (adaptive, rho, multiplier) in conditions(args.rho, args.initial_spreads).items():
            w.ppo.adaptive_spread = adaptive
            w.ppo.noise_rho = rho
            w.ppo.init_spread_multiplier = multiplier
            run = args.out/str(seed)/name
            print("Training", run, flush=True)
            train(run, cfg)
