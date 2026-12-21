"""Diagnose direct placements without changing the environment or official score.

Run python -m research.placement_audit FOLDER [--goal sponge_left ...].
Replay mean actions on the final evaluation seed. All events are counts and
can overlap. Compare strict carry to a diagnostic that requires the center
over the tray while gripped, with the same full containment at release.
"""
import argparse
import csv
from pathlib import Path
import sys

import torch
import warp as wp

from src.evaluation.rollout import reset_trial
from src.policy.checkpoint import load_weights, saved_config
from src.policy.model import policy
from src.sim.env import LiftEnv, setup
from src.sim.geometry import FOREIGN_CONTACT, TRAY_CONTACT
from src.tasks.placement import footprint, placement, settled


def replay(env, net, goal):
    task = env.sort
    if not task.direct or goal not in task.names or not task.goals[task.names.index(goal)].destination:
        raise ValueError(f"Choose a placement in {task.names}")
    reset_trial(env)
    task.instruct(env, torch.full_like(task.goal, task.names.index(goal)))
    actor = net.episode()
    events = []
    rest = torch.zeros_like(task.rest)
    centered = torch.zeros_like(env.done)
    for _ in range(env.limit):
        live = ~env.done
        action = actor.mean(env.rgb, env.observe()[0])
        env.step(action.masked_fill(~live[:, None], 0.))
        grip = env.grasp & env.free
        lateral = env.xyz[:, 1]*task.target_y.sign()
        desired = lateral > 0
        # Allow a gripped object with overhanging corners to enter carry
        # memory. Leaving the tray still clears it. Never feed this to PPO.
        flags = wp.to_torch(env.flag_buffer)
        offset = torch.stack([env.xyz[:, 0]-task.c.center_x, lateral-task.c.pitch], 1)
        high = grip & (env.xyz[:, 2] >= task.c.base_height+task.c.rim+env.half[:, 2])
        centered, _, _, release = placement(
            offset, footprint(env.sponge[:, 3:], env.half), -task.bounds, task.bounds,
            rim=task.c.rim, carried=centered | high, carrying=high,
            on_base=((flags & TRAY_CONTACT) != 0).any(0),
            clear=((flags & FOREIGN_CONTACT) == 0).all(0))
        v, omega = (task.pair.velocity if task.pair else task.velocity).split(3, 1)
        slow = settled(release, (env.xyz-env.ee).norm(dim=1), v.norm(dim=1), omega.norm(dim=1), task.c)
        rest = (rest+1)*slow
        events.append(torch.stack([task.picked, grip & (lateral > task.c.pitch/2),
                                   grip & (lateral < -task.c.pitch/2), centered,
                                   desired & task.carried, desired & task.supported,
                                   desired & task.released, rest >= task.c.settle_ticks], 1) & live[:, None])
    env.check()
    keys = ("lift", "halfway", "opposite", "center_over", "full_over", "supported",
            "released", "center_settled")
    any_tick = torch.stack(events).any(0)
    if (env.success & ~any_tick[:, -1]).any():
        raise AssertionError("A strict win must also satisfy the center criterion")
    return dict(goal=goal, starts=env.n, wins=int(env.success.sum()),
                wrong_object=int(task.wrong_object.sum()), wrong_tray=int(task.wrong.sum()),
                timeouts=int((~env.done).sum()), **dict(zip(keys, any_tick.sum(0).tolist(), strict=True)),
                timeout_center_settled=int((~env.done & any_tick[:, -1]).sum()),
                timeout_gripped=int((~env.done & grip).sum()))


@torch.no_grad()
def audit(folder, goals):
    cfg = saved_config(folder)
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(load_weights(folder/"final.pt"))
    rows = [dict(run=folder.name, eval_seed=cfg.lift.eval_seed, **replay(env, net, goal))
            for goal in goals or [cfg.lift.sort.holdout]]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--goal", nargs="+")
    args = parser.parse_args()
    audit(args.folder, args.goal)
