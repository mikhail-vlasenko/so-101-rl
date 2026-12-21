"""Fixed-duration exploration with no extrinsic reward before standard transfer.

Keep segmentation and entropy except for the two isolation controls. Hide all privileged
critic channels and zero the value head initially, so the no-bonus variant
has exactly zero actor advantage. Restore the original critic for subsequent
drawer training. Diagnostics never enter the policy, bonus or return.
"""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.metrics.episodes import scalars
from src.policy.checkpoint import load_weights, save_config
from src.policy.model import policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config
from src.sim.env import LiftEnv, setup
from src.training.ppo import PPO
from src.training.visual_curiosity import VisualCuriosity


class ExplorationEnv(LiftEnv):
    def reset(self):
        super().reset()
        self.seen = self.workspace.visible_pixels(self) > 0
        self.visits = []
        self.timeout_only = torch.zeros_like(self.success)

    @property
    def done(self):
        return self.timeout_only

    def observe(self):
        state, critic = super().observe()
        critic[:, state.shape[1]:] = 0
        return state, critic

    def step(self, action):
        reward = super().step(action)
        self.seen |= self.workspace.visible_pixels(self) > 0
        # Occupancy at 2 cm resolution in the base frame, plus drawer extension.
        self.visits.append(torch.cat((self.ee, self.drawer.position[:, None]), 1).clone())
        return torch.zeros_like(reward)

    def coverage(self):
        positions = torch.stack(self.visits)
        bins = (positions/.02).floor().int().cpu().numpy()
        cells = len(np.unique(bins.reshape(-1, 4), axis=0))
        return dict(seen=self.seen.float().mean().item(), cells=cells)


VARIANTS = {
    "static": ("none", "random"),
    "plain": ("none", "random"),
    "masks": ("none", "random"),
    "entropy": ("none", "random"),
    "random": ("episodic", "random"),
    "frozen": ("episodic", "frozen"),
    "live": ("episodic", "live"),
    "ema": ("episodic", "ema"),
    "disagreement": ("disagreement", "random"),
}


def run(out, parent, seed, variant, updates):
    method, encoder = VARIANTS[variant]
    cfg = config(["recipe=drawer_visual", f"lift.drawer.curiosity.method={method}",
                  f"lift.drawer.curiosity.visual.encoder={encoder}", f"lift.seed={seed}",
                  f"lift.run_name=free-{variant}", f"lift.drawer.experiment=free-{variant}",
                  f"lift.init_checkpoint={parent}", f"lift.updates={updates}",
                  "lift.ppo.lr=0.00008", "lift.ppo.final_lr=0.00008"])
    w = cfg.lift
    if variant == "masks":
        w.ppo.entropy = 0.
    if variant == "entropy":
        w.hiwonder.segmentation_weight = 0.
    out.mkdir(parents=True)
    setup(seed)
    env = ExplorationEnv(cfg)
    env.reset()
    net = policy(env)
    net.initialize(load_weights(parent), spread_multiplier=w.ppo.init_spread_multiplier)
    mask = Segmentation(net).cuda().to(memory_format=torch.channels_last)
    save_config(out, w, "transfer")
    original = copy.deepcopy(net.critic.state_dict())
    with torch.no_grad():
        net.critic[-1].weight.zero_()
        net.critic[-1].bias.zero_()
    opt = torch.optim.Adam([*net.parameters(), *mask.parameters()], lr=w.ppo.lr, fused=True)
    bonus = None if method == "none" else VisualCuriosity(w.drawer.curiosity, net.logstd.device, seed, net)
    learner = PPO(net, w.ppo, bonus)
    start = perf_counter()
    with (out/"train.jsonl").open("w") as log:
        for i in range(updates):
            # Keep reset and action draws paired even when skipping optimization.
            setup(seed+1000+i)
            batch, metrics = learner.collect(env)
            if variant != "static":
                metrics.update(learner.update(opt, batch, mask, w.hiwonder.segmentation_weight))
            del batch
            row = scalars(metrics)
            if row["return"] != 0 or row["active_steps"] != env.n*env.limit:
                raise RuntimeError("Extrinsic feedback leaked into exploration")
            row.update(env.coverage())
            row.update(iteration=i+1, steps=(i+1)*env.n*env.limit, seconds=perf_counter()-start)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print("FREE", variant, i+1, row["drawer_open"], row["success"], row["cells"], flush=True)
    net.critic.load_state_dict(original)
    torch.save(net.state_dict(), out/"final.pt")
    torch.save(mask.state_dict(), out/"segmentation.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--updates", type=int, default=30)
    args = parser.parse_args()
    run(args.out, args.parent, args.seed, args.variant, args.updates)
