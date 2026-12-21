"""Audit retention of the parent task and drift on common drawer histories.

Replay the mean policy on the same fully randomized lift starts. Measure
conditional action KL on one fixed noisy batch collected with the transferred
parent, then test retrieval at increased solver limits on a new set of starts.
"""
import argparse
import json
from pathlib import Path

import torch

from research.drawer_audit import reference_env, trial as drawer_trial
from src.evaluation.replay import ReplayLift, fingerprint, trial as lift_trial
from src.policy.checkpoint import load_policy, load_weights, saved_config
from src.policy.model import policy
from src.policy.settings import config
from src.sim.env import setup
from src.training.ppo import PPO, action_params, minibatches, reference_kl


@torch.no_grad()
def audit(out, parent, folders, seed, worlds):
    out.mkdir(parents=True)
    cfg = config(["recipe=drawer_visual", f"lift.eval_seed={seed}", f"lift.worlds={worlds}",
                  "lift.ppo.epochs=1"])
    w = cfg.lift
    drawer = reference_env(cfg, 4)
    reference = policy(drawer).eval()
    reference.initialize(load_weights(parent/"final.pt"), spread_multiplier=w.ppo.init_spread_multiplier)
    # Evaluation environments continue after a win. Only use live prefixes for KL.
    drawer.terminate = True
    setup(seed+1)
    batch, _ = PPO(reference, w.ppo).collect(drawer)
    drawer.terminate = False
    histories = fingerprint([batch["action"], batch["valid"]])
    samples = list(minibatches(batch.select("rgb", "state", "action", "valid"), reference.sequence, w.ppo))
    del batch
    lift_cfg = saved_config(parent)
    lift_cfg.lift.eval_seed = seed
    lift_cfg.lift.worlds = worlds
    setup(seed)
    lift = ReplayLift(lift_cfg, evaluation=True)
    signature = None
    for folder in (parent, *folders):
        net = reference if folder == parent else load_policy(folder, device="cuda")
        start, row = lift_trial(lift, net, False)
        lift_start = fingerprint([start, lift.half])
        result, _ = drawer_trial(drawer, net)
        ids = (lift_start, result["starts"])
        if signature is not None and signature != ids:
            raise ValueError("Unpaired evaluation starts")
        signature = ids
        divergences = []
        for sample, positions in samples:
            mean, _, _, _, logstd, _, _ = net.forward_prepared(
                sample["rgb"], sample["state"], steps=net.sequence, positions=positions)
            sample["loc"], sample["scale"] = action_params(
                mean, logstd, sample["action"], net.rho, w.ppo.batch//net.sequence, positions)
            divergences.append(len(sample)*reference_kl(reference, sample, positions))
        kl = torch.stack(divergences).sum()/sum(len(s) for s, _ in samples)
        result.update(source=folder.name, seed=seed, lift_starts=lift_start,
                      lift=int(row["ten"].sum()), lift_flags=int(row["solver_limit"].sum()),
                      histories=histories, kl=float(kl))
        print("TRANSFER", json.dumps(result, allow_nan=False), flush=True)
        (out/(folder.name+".json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    audit(args.out, args.parent, args.folders, args.seed, args.worlds)
