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

from src.evaluation.metrics import hold_events
from src.evaluation.replay import ReplayLift, fingerprint
from src.evaluation.rollout import reset_trial
from src.policy.checkpoint import load_weights, saved_config
from src.policy.model import policy
from src.policy.settings import config
from src.sim.env import setup
from src.sim.scene import lift_scene
from src.tasks import drawer
from real.twin.constants import DRIVE_SESSION


def checkpoints(folder, seconds, initial, *, steps_only=False):
    if steps_only and (not seconds or initial):
        raise ValueError("Use --steps-only with --seconds and without --initial")
    rows = [json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()]
    result = []
    if initial:
        result.append((0, folder/"initial.pt"))
    steps = [(rows[int(p.stem[4:])-1]["seconds"], p) for p in folder.glob("step*.pt")]
    for limit in seconds:
        if steps_only or limit < rows[-1]["seconds"]:
            eligible = [item for item in steps if item[0] <= limit]
            if not eligible:
                raise ValueError(f"No periodic checkpoint in {folder} by {limit}s")
            result.append(max(eligible))
    if not steps_only:
        result.append((rows[-1]["seconds"], folder/"final.pt"))
    return result


@torch.no_grad()
def trial(env, net):
    reset_trial(env)
    signature = fingerprint([env.q, env.rgb])
    memory = net.episode()
    touched = torch.zeros_like(env.success)
    pinch, floor, opened = touched.clone(), touched.clone(), touched.clone()
    held = torch.zeros_like(env.streak)
    peak = torch.zeros_like(env.table_peak_n)
    high = []
    limited = torch.zeros_like(env.success)
    for t in range(1, env.limit+1):
        active = ~env.success
        state, _ = env.observe()
        # Keep acting for the full deadline to measure retention. Contact,
        # solver and opening diagnostics stop on the first winning tick.
        env.step(memory.mean(env.rgb, state))
        limited |= active & (env.overflow != 0)
        touched |= active & env.drawer.contact
        floor |= active & env.table_contact
        peak = torch.where(active, torch.maximum(peak, env.table_peak_n), peak)
        opened |= active & env.drawer.opened
        _, grip, lifted = env.substeps()
        pinch |= active & grip.any(0)
        high.append(lifted)
        held.masked_fill_(active & env.success, t)
    env.check()
    win = held > 0
    # Check the online win tick independently against every physics sample.
    first, duration, final = hold_events(torch.cat(high), env.required)
    expected = (first+env.steps-1)//env.steps
    torch.testing.assert_close(torch.where(win, held, env.limit+1), expected.to(held.dtype))
    longest = duration*env.model.opt.timestep
    seconds = (held[win]*env.steps*env.model.opt.timestep).cpu().numpy()
    result = dict(starts=signature, worlds=env.n, handle=int(touched.sum()), opened=int(opened.sum()),
                  pinch=int(pinch.sum()), high=int((duration > 0).sum()), wins=int(win.sum()),
                  one_s=int((longest >= 1).sum()), two_s=int((longest >= 2).sum()),
                  at_end=int(final.sum()),
                  win_handle=int((win & touched).sum()), win_no_limit=int((win & ~limited).sum()),
                  ten=int((seconds <= 10).sum()), table=int(floor.sum()),
                  win_no_table=int((win & ~floor).sum()), peak_p95_n=round(float(peak.quantile(.95)), 2),
                  solver_limit=int(limited.sum()),
                  median_s=round(float(np.median(seconds)), 2) if len(seconds) else None)
    return result, win.cpu().numpy()


def compare(env, folders, out, seconds, initial, *, steps_only=False):
    out.mkdir(parents=True, exist_ok=False)
    reference = signature = None
    for folder in folders:
        settings = saved_config(folder).lift
        if not drawer.enabled(settings) or settings.seed == env.w.eval_seed:
            raise ValueError(f"Expected a drawer policy and a fresh seed for {folder}")
        net = policy(env, settings=settings).eval()
        for elapsed, path in checkpoints(folder, seconds, initial, steps_only=steps_only):
            net.load_state_dict(load_weights(path))
            result, wins = trial(env, net)
            if reference is None:
                reference, signature = wins, result["starts"]
            if result["starts"] != signature:
                raise ValueError("Mismatched initial scene or wrist image")
            result.update(seed=env.w.eval_seed, drive_session=DRIVE_SESSION,
                          folder=folder.name, checkpoint=path.name,
                          iterations=env.model.opt.iterations, ls_iterations=env.model.opt.ls_iterations,
                          seconds=round(elapsed, 2), gained=int((wins & ~reference).sum()),
                          lost=int((reference & ~wins).sum()))
            print("DRAWER", json.dumps(result, allow_nan=False), flush=True)
            result["lift_bits"] = np.packbits(wins).tobytes().hex()
            (out/f"{folder.name}-{path.stem}.json").write_text(json.dumps(result, indent=2)+"\n")


def reference_env(cfg, solver_factor):
    """Raise both Newton and line-search caps before Warp graph capture."""
    if solver_factor < 1:
        raise ValueError("Expected a positive solver factor")
    setup(cfg.lift.eval_seed)
    scene = lift_scene(cfg.lift)
    scene.option.iterations *= solver_factor
    scene.option.ls_iterations *= solver_factor
    return ReplayLift(cfg, evaluation=True, scene=scene)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--solver-factor", type=int, default=1)
    parser.add_argument("--initial", action="store_true")
    parser.add_argument("--steps-only", action="store_true",
                        help="Replay only periodic checkpoints, even on interrupted runs")
    parser.add_argument("--seconds", action="append", type=int, default=[])
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    cfg = config(["recipe=drawer", f"lift.worlds={args.worlds}", f"lift.eval_seed={args.seed}"])
    compare(reference_env(cfg, args.solver_factor), args.folders, args.out, args.seconds, args.initial,
            steps_only=args.steps_only)
