"""Compare drawer checkpoints on the same closed, held-out cabinet starts.

Use the reference drawer recipe for *every* rollout, including policies
trained with shortened episodes or auxiliary rewards. Report physical
events only through first success and compare exact binary outcomes by
paired start. Seconds exclude initialization, loading and evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import drawer
from src.eval import saved_config
from src.lift_env import config
from src.lift_replay import ReplayLift, fingerprint
from src.train import policy, setup


def checkpoints(folder, seconds, initial):
    rows = [json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()]
    result = []
    if initial:
        result.append((0, folder/"initial.pt"))
    steps = [(rows[int(p.stem[4:])-1]["seconds"], p) for p in folder.glob("step*.pt")]
    for limit in seconds:
        if limit < rows[-1]["seconds"]:
            result.append(max(item for item in steps if item[0] <= limit))
    result.append((rows[-1]["seconds"], folder/"final.pt"))
    return result


@torch.no_grad()
def trial(env, net):
    w = env.w
    torch.manual_seed(w.eval_seed)
    env.reset()
    signature = fingerprint([env.q, env.rgb])
    memory = net.episode()
    touched = torch.zeros_like(env.success)
    pinch, floor, opened = touched.clone(), touched.clone(), touched.clone()
    held = torch.zeros_like(env.streak)
    peak = torch.zeros_like(env.table_peak_n)
    high = torch.zeros_like(held)
    for t in range(1, env.limit+1):
        active = ~env.success
        state, _ = env.observe()
        env.step(memory.mean(env.rgb, state).masked_fill(~active[:, None], 0.))
        touched |= active & env.drawer.contact
        floor |= active & env.table_contact
        peak = torch.where(active, torch.maximum(peak, env.table_peak_n), peak)
        opened |= active & env.drawer.opened
        _, grip, lifted = env.substeps()
        pinch |= active & grip.any(0)
        high += active & lifted.any(0)
        held.masked_fill_(active & env.success, t)
    env.check()
    win = held > 0
    seconds = (held[win]*env.steps*env.model.opt.timestep).cpu().numpy()
    result = dict(starts=signature, worlds=env.n, handle=int(touched.sum()), opened=int(opened.sum()),
                  pinch=int(pinch.sum()), high=int((high > 0).sum()), wins=int(win.sum()),
                  ten=int((seconds <= 10).sum()), table=int(floor.sum()),
                  win_no_table=int((win & ~floor).sum()), peak_p95_n=round(float(peak.quantile(.95)), 2),
                  solver_limit=int((env.overflow != 0).sum()),
                  median_s=round(float(np.median(seconds)), 2) if len(seconds) else None)
    return result, win.cpu().numpy()


def compare(env, folders, out, seconds, initial):
    out.mkdir(parents=True, exist_ok=False)
    reference = signature = None
    for folder in folders:
        settings = saved_config(folder).lift
        if not drawer.enabled(settings) or settings.seed == env.w.eval_seed:
            raise ValueError(f"Expected a drawer policy and a fresh seed for {folder}")
        net = policy(env, settings=settings).eval()
        for elapsed, path in checkpoints(folder, seconds, initial):
            net.load_state_dict(torch.load(path, weights_only=True))
            result, wins = trial(env, net)
            if reference is None:
                reference, signature = wins, result["starts"]
            if result["starts"] != signature:
                raise ValueError("Mismatched initial scene or wrist image")
            result.update(seed=env.w.eval_seed, folder=folder.name, checkpoint=path.name,
                          seconds=round(elapsed, 2), gained=int((wins & ~reference).sum()),
                          lost=int((reference & ~wins).sum()))
            print("DRAWER", json.dumps(result, allow_nan=False), flush=True)
            result["lift_bits"] = np.packbits(wins).tobytes().hex()
            (out/f"{folder.name}-{path.stem}.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--initial", action="store_true")
    parser.add_argument("--seconds", action="append", type=int, default=[])
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    cfg = config(["+recipe=drawer", f"lift.worlds={args.worlds}", f"lift.eval_seed={args.seed}"])
    setup(args.seed)
    compare(ReplayLift(cfg, evaluation=True), args.folders, args.out, args.seconds, args.initial)
