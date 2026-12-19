"""Paired wrist evaluations, including a 150 Hz hold audit.

A shift occurs after shift_tick complete control intervals. Exclude a start
from all four paired conditions if it has touched the arm by the intervention
or if placing the sponge at its new position would intersect the arm.
"""
import json

import numpy as np
from omegaconf import OmegaConf
import torch
import warp as wp

from research.train_wrist import arguments, policy, setup
from research.wrist import Wrist, config


def sustained(mask, count):
    return mask.unfold(0, count, 1).all(-1)


@torch.no_grad()
def rollout(env, net, mode, shift, save=False):
    w = env.w
    torch.manual_seed(w.eval_seed)
    env.reset()
    initial = env.q.clone()
    direction = (torch.arange(env.n, device="cuda") % 2)*2-1
    frames, controls, qpos = [], [], []
    observed, hits, grips, heights, floor = [], [], [], [], []
    if mode == "constant":
        fixed = env.rgb[:1].clone().expand_as(env.rgb)
    for i in range(w.horizon):
        if i == w.shift_tick:
            if mode == "frozen":
                fixed = env.rgb.clone()
            if shift:
                env.xyz[:, 0] += direction*w.shift_m
                env.render()
        image = env.rgb
        if mode == "constant" or (mode == "frozen" and i >= w.shift_tick):
            image = fixed
        state, _ = env.observe()
        if save:
            frames.append((image*255).round().byte())
            qpos.append(env.q.clone())
        env.step(net.mean(image, state))
        if save:
            controls.append(wp.to_torch(env.drive.out).clone())
        hit, grip, high = env.substeps()
        floor.append(((wp.to_torch(env.flag_buffer) & 16) != 0).any(0))
        hits.append(hit)
        grips.append(grip)
        heights.append(high)
        observed.append(torch.cat([env.xyz, env.ee, env.grasp[:, None], env.free[:, None]], 1))
    env.check()
    obs = torch.stack(observed)
    hit, grip, high = map(torch.cat, (hits, grips, heights))
    t = w.shift_tick*env.steps
    valid = ~hit[:t+1].any(0)
    held = sustained(high, w.hold_ticks*env.steps)
    success = held.any(0)
    # First attempt ends at first release after a loaded pinch lasting a full tick.
    acquired = sustained(grip, env.steps).cummax(0).values
    released = (acquired & ~grip[env.steps-1:]).cummax(0).values
    first = (held & ~released[(w.hold_ticks-1)*env.steps:]).any(0)
    # Count a drop only after an opposed lift above target. Require loss of
    # loaded contact for an entire control interval to reject momentary gaps.
    drops = (sustained(~grip, env.steps) & high.cummax(0).values[env.steps-1:]).any(0)
    # Horizontal movement while supported, excluding the imposed teleport.
    xy = obs[:, :, :2]
    base = initial[:, env.cube_index:env.cube_index+2]
    delta = torch.diff(xy, dim=0, prepend=base[None])
    if shift:
        delta[w.shift_tick, :, 0] -= direction*w.shift_m
    slide = (delta.norm(dim=2)*(obs[:, :, 7] == 0)).sum(0)
    result = dict(valid=valid, success=success, first=first, drop=drops,
                  pinch=grip.any(0), sampled=env.success, final=held[-1],
                  slide_mm=slide*1000, peak_mm=obs[:, :, 2].amax(0)*1000,
                  floor=torch.stack(floor).any(0), solver_limit=env.overflow != 0)
    if save:
        result.update(q=torch.stack(qpos), rgb=torch.stack(frames),
                      ctrl=torch.cat(controls), final_q=env.q.clone())
    result.update(initial=initial, obs=obs, sign=direction)
    return {name: x.cpu().numpy() for name, x in result.items()}


def report(result, mask):
    return {key: round(float(x[mask].mean()), 6)
            for key, x in result.items() if x.ndim == 1 and key != "sign"}


def compare(trials):
    ref = trials["live"]
    eligible = np.logical_and.reduce([x["valid"] for x in trials.values()])
    assert eligible.any(), "No collision-free pre-contact shifts"
    for r in trials.values():
        np.testing.assert_array_equal(r["initial"], ref["initial"])
    scores = {name: report(x, eligible) for name, x in trials.items()}
    y = {name: x["success"][eligible].astype(float) for name, x in trials.items()}
    effect = y["shift_live"] - y["shift_frozen"] - y["live"] + y["frozen"]
    # Remove the ordinary motion due to freezing, project onto shift direction.
    x = {name: v["obs"][:, eligible, 3] for name, v in trials.items()}
    dx = x["shift_live"] - x["shift_frozen"] - x["live"] + x["frozen"]
    correction = (dx * ref["sign"][eligible]).mean(axis=1)*1000
    return dict(n=int(eligible.sum()), scores=scores, advantage=float(effect.mean()),
                paired_se=float(effect.std()/np.sqrt(len(effect))),
                correction_mm=correction.round(3).tolist()), eligible


def evaluate(out, overrides):
    cfg = config()
    cfg.wrist = OmegaConf.load(out/"config.yaml")
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in {"wrist.shift_tick", "wrist.shift_m", "wrist.eval_seed"}:
            raise ValueError(f"Unknown evaluation override {key}")
        OmegaConf.update(cfg, key, float(value) if key == "wrist.shift_m" else int(value))
    w = cfg.wrist
    assert 0 < w.shift_tick < w.horizon and w.shift_m > 0
    setup(w.eval_seed)
    env = Wrist(cfg, evaluation=True)
    env.reset()
    net = policy(env).eval()
    checkpoints = sorted(out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
    progress = [json.loads(row) for row in (out/"train.jsonl").read_text().splitlines()]
    history = []
    for path in [out/"initial.pt", *checkpoints, out/"final.pt"]:
        net.load_state_dict(torch.load(path, weights_only=True))
        final = path.stem == "final"
        live = rollout(env, net, "live", False, save=final)
        if path.stem == "initial":
            sec = 0
        else:
            index = -1 if final else int(path.stem[4:])-1
            sec = progress[index]["seconds"]
        row = dict(seconds=round(sec, 3), **report(live, slice(None)))
        history.append(row)
        print(path.stem, row, flush=True)
    trials = {"live": live,
              "frozen": rollout(env, net, "frozen", False),
              "shift_live": rollout(env, net, "live", True, save=True),
              "shift_frozen": rollout(env, net, "frozen", True, save=True)}
    paired, eligible = compare(trials)
    constant = report(rollout(env, net, "constant", False), slice(None))
    summary = dict(history=history, paired=paired, constant=constant,
                   shift_tick=w.shift_tick, shift_m=w.shift_m)
    print(json.dumps(summary["paired"]), "constant", constant)
    dest = out/f"eval{w.shift_tick}"
    if w.shift_m != OmegaConf.load(out/"config.yaml").shift_m:
        dest = out/f"eval{w.shift_tick}_{1000*w.shift_m:g}mm"
    dest.mkdir(exist_ok=True)
    (dest/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    for name in ("live", "shift_live", "shift_frozen"):
        trial = trials[name]
        # Only selected rows need full image sequences on disk.
        chosen = np.flatnonzero(eligible)[:16]
        np.savez(dest/f"{name}.npz", rows=chosen, rgb=trial["rgb"][:, chosen],
                 q=trial["q"][:, chosen], success=trial["success"], sign=trial["sign"],
                 eligible=eligible, obs=trial["obs"])
    np.savez(out/"replay.npz", q=live["initial"], ctrl=live["ctrl"], final=live["final_q"],
             sampled=live["sampled"], success=live["success"], held=live["final"])


if __name__ == "__main__":
    args = arguments()
    evaluate(args.run, args.overrides)
