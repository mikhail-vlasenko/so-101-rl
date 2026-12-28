"""Frozen CPU wrist actor. Omit --live for hardware-free replay.

    python -m real.rollout.wrist_rollout --run RUN --dry-run trace.npz

Without a trace, exercise the actor at encoder midpoints on black frames.
Live prompt changes are newline-delimited on stdin. Dense replacements must
already be in the local embedding cache so encoding never blocks motion.
See research/frozen_wrist_rollout_report.md for the NPZ schema and bench gates.
"""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import select
import sys
import time

import numpy as np
import torch

from real.rollout.wrist_io import (
    HEIGHT, WIDTH, Live, Replay, build_arm, check_pose, check_raw, sensor_rgb,
)
from real.twin.constants import DRIVE_SESSION
from src.policy import instruction
from src.policy.checkpoint import load_policy
from src.policy.model import motor_state
from src.workbench.vocabulary import goal_vectors, vocabulary

LOG_DIR = Path("outputs/real_rollouts")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", default="final.pt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", type=Path, help="Offline wrist trace (.npz)")
    mode.add_argument("--live", action="store_true", help="Enable torque after preflight")
    parser.add_argument("--allow-drive-mismatch", action="store_true", help="Offline inspection only")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--ticks", type=int, help="Shorten a rollout")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--camera", type=int, help="Wrist V4L2 index")
    parser.add_argument("--capture-delay-ms", type=float, help="Measured exposure to read latency")
    parser.add_argument("--park", action="store_true", help="Fold on normal completion only")
    args = parser.parse_args(argv)
    if args.live and args.allow_drive_mismatch:
        parser.error("--allow-drive-mismatch is offline only")
    if args.live and (args.camera is None or args.camera < 0 or args.capture_delay_ms is None):
        parser.error("--live requires --camera and --capture-delay-ms")
    if args.ticks is not None and args.ticks < 1:
        parser.error("Expected a positive --ticks")
    if (args.run / args.checkpoint).resolve().parent != args.run.resolve():
        parser.error("Checkpoint must belong to the specified run")
    return args


def commands(w, dim, prompt):
    if not dim:
        if prompt:
            raise ValueError("Single-task policy does not accept a prompt")
        return {"": torch.empty(1, 0)}
    if not prompt:
        raise ValueError("Goal-conditioned policy requires --prompt")
    mode = w.sort.get("goal_encoder", "bits")
    if mode == "bits":
        goals, _, _ = vocabulary(w.sort)
        labels = [instruction.phrase(g) for g in goals]
        vectors = goal_vectors(w, goals)
    else:
        # Populate the initial vector before opening any device. Preload the
        # rest so a switch needs only a dictionary lookup in the tick loop.
        instruction.embed_phrases([prompt], mode)
        labels = list(json.loads((instruction.CACHE_DIR / f"{mode}.json").read_text()))
        vectors = instruction.embed_phrases(labels, mode)
    if vectors.shape != (len(labels), dim) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid goal embedding width or values")
    result = dict(zip(labels, vectors.split(1), strict=True))
    if prompt not in result:
        raise ValueError(f"Use one of {labels}")
    return result


def stdin_prompts():
    """Read complete lines without blocking on partial terminal/pipe input."""
    pending = b""
    while True:
        if b"\n" not in pending and select.select([sys.stdin], [], [], 0)[0]:
            chunk = os.read(sys.stdin.fileno(), 4096)
            if not chunk:
                return
            pending += chunk
        line, sep, rest = pending.partition(b"\n")
        if sep:
            pending = rest
            yield line.decode().strip()
        else:
            yield ""


def vector(x):
    if np.shape(x) != (6,) or not np.isfinite(x).all():
        raise ValueError(f"Expected six finite joint values, got {x}")
    return torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)


def predict(actor, sample, arm, goal, q, velocity, target):
    cfg = actor.net.run_config
    sample.check(cfg.wrist_rollout)
    check_pose(arm, q)
    start = time.monotonic()
    motor = motor_state(vector(q), vector(velocity), torch.from_numpy(arm.prev_actions),
                        vector(target), vector(np.array(cfg.lift.arm_low)))
    state = torch.cat((motor, goal), 1)
    action = actor.mean(sensor_rgb(sample.rgb, cfg.lift.size), state)[0].numpy()
    if not np.isfinite(action).all():
        raise ValueError("Nonfinite wrist action")
    sample.check(cfg.wrist_rollout)
    return action, motor, 1000*(time.monotonic()-start)


def rollout(net, arm, source, count, prompt, goals, log, updates):
    """One actor episode across prompt switches. Done has no control path."""
    w = net.run_config.lift
    actor = net.episode()
    live = isinstance(source, Live)
    trace = {} if live else source.trace
    streak = 0
    latched = False
    for i in range(count):
        update = next(updates, "")
        if update and update != prompt:
            if update not in goals:
                raise ValueError(f"Unknown or uncached prompt {update!r}")
            prompt = update
            streak, latched = 0, False
        sample = source.sample() if live else source.sample(i)
        q = trace["q"][i] if "q" in trace else arm.qpos
        velocity = trace["qvel"][i] if "qvel" in trace else arm.qvel
        target = trace["target"][i] if "target" in trace else arm.ctrl_target
        action, motor, infer_ms = predict(actor, sample, arm, goals[prompt], q, velocity, target)
        previous_raw = arm.prev_raw_target
        packets = []
        t_wall = time.time()
        applied = arm.tick(action, preview_packet=None if live else packets.append)
        check_pose(arm, arm.qpos)
        if not live:
            for packet in packets:
                check_raw(arm.limiter.jm, packet)
                if (np.abs(previous_raw-packet) > arm.max_raw_delta).any():
                    raise ValueError("Replay packet exceeds per-tick clamp")
        probability = None
        fired = False
        if actor.done_prob is not None:
            probability = actor.done_prob.item()
            if math.isfinite(probability):
                streak = streak+1 if actor.done_prob >= w.ppo.done_threshold else 0
                fired = streak == w.ppo.done_streak
                latched |= fired
            else:
                probability, streak = None, 0
        status = dict(tick=i+1, prompt=prompt, done_prob=probability,
                      done_fired=fired, done_latched=latched)
        row = dict(status, t_wall=t_wall, frame_age_ms=sample.frame_age_ms,
                   encoder_age_ms=sample.encoder_age_ms, dropped_frames=sample.dropped_frames,
                   infer_ms=infer_ms, q=q.tolist(), qvel=velocity.tolist(), target=target.tolist(),
                   motor=motor[0].tolist(), profile=arm.profile.pos.tolist(),
                   action=applied.tolist(), raw_target=arm.prev_raw_target.tolist())
        if not live:
            row["packets"] = np.asarray(packets).tolist()
            source.verify(i, row)
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        print("WRIST", json.dumps(status, allow_nan=False), flush=True)


@torch.inference_mode()
def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(1)
    net = load_policy(args.run, args.checkpoint)
    cfg = net.run_config
    w, limits = cfg.lift, cfg.wrist_rollout
    if "drive_session" not in w or w.drive_session != DRIVE_SESSION:
        if not args.allow_drive_mismatch:
            raise ValueError(f"Expected drive_session {DRIVE_SESSION}")
        print("WARNING: offline inspection with mismatched drive_session", file=sys.stderr)
    if args.live and not 0 <= args.capture_delay_ms < limits.frame_timeout_ms:
        raise ValueError("Invalid capture delay")
    if not isinstance(net.sequence, int) or net.sequence < 1:
        raise ValueError("Expected a positive episode length")
    if (net.motor_dim != 24 or not 0 < w.size <= HEIGHT
            or w.size != net.rgb_size*(2 if w.input_mode == "area2" else 1)
            or not math.isclose(w.hiwonder.aspect, WIDTH/HEIGHT, rel_tol=1e-5)):
        raise ValueError("Incompatible wrist resolution or motor layout")
    prompt = args.prompt.strip()
    goals = commands(w, net.goal_dim, prompt)
    if args.live:
        source = Live(limits, args.capture_delay_ms)
        count = net.sequence
        updates = stdin_prompts() if net.goal_dim else iter(())
    else:
        source = Replay(args.dry_run, w.size, net.sequence)
        count = source.count
        updates = iter(source.trace["prompt"]) if "prompt" in source.trace else iter(())
    if args.ticks is not None:
        if args.ticks > count:
            raise ValueError("--ticks exceeds episode or replay length")
        count = args.ticks
    arm = build_arm(cfg, source)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{time.time_ns()}-{'live' if args.live else 'dry'}.jsonl"
    print(f"Wrist log {path}", flush=True)
    if args.live:
        print("LIVE. Torque stays on after stop. A hold requires a responsive bus.", flush=True)
    with ExitStack() as stack:
        log = stack.enter_context(path.open("x"))
        if args.live:
            source.connect(stack, args.camera, args.port, cfg.motion_trials.lerobot)
        arm.boot()
        completed = False
        try:
            if args.live:
                # A disposable episode validates the complete input path without
                # consuming the deployed actor's first recurrent transition.
                predict(net.episode(), source.sample(), arm, goals[prompt],
                        arm.qpos, arm.qvel, arm.ctrl_target)
                source.enable(arm)
            rollout(net, arm, source, count, prompt, goals, log, updates)
            completed = True
        finally:
            # SIGINT raises KeyboardInterrupt. Faults and stops cancel the
            # outstanding goal with a fresh hold, never a blind return ramp.
            rest = cfg.real_rest if completed and args.park else None
            arm.end_episode(rest, lambda: False)
    return path


if __name__ == "__main__":
    main()
