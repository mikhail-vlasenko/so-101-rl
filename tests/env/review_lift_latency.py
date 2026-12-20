"""GPU timing contracts and opt-in paired wrist lift evaluation."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from src.evaluation.metrics import report
from src.evaluation.rollout import rollout
from src.policy.checkpoint import saved_config
from src.policy.model import policy
from src.policy.settings import config
from src.sim.env import setup, ANGLE_SCALE, LiftEnv


def test_subtick_delay():
    env = LiftEnv(config(["lift.worlds=64", "lift.latency.enabled=true",
                        "lift.dr.scale=0", "lift.hiwonder.enabled=false",
                        "lift.latency.camera_ms=[80,80]", "lift.latency.encoder_ms=[10,10]",
                        "lift.latency.command_ms=[10,10]", "lift.latency.drop_probability=0"]))
    env.reset()
    initial = env.q.clone()
    image = env.rgb.clone()
    lag = env.latency
    old = initial[:, env.joints].expand_as(wp.to_torch(env.applied))
    for i in range(3):
        env.step(torch.full_like(env.actions, .45))
        profile = wp.to_torch(env.drive.out)
        signals = torch.cat([old, profile])
        torch.testing.assert_close(wp.to_torch(env.applied), (signals[8:18]+signals[9:19])/2)
        torch.testing.assert_close(wp.to_torch(env.d.ctrl), wp.to_torch(env.applied)[-1])
        old = profile.clone()
        history = wp.to_torch(lag.q)
        torch.testing.assert_close(history[-1], env.q)
        torch.testing.assert_close(wp.to_torch(lag.camera.qpos), history[-13])
        if i == 0:
            torch.testing.assert_close(initial, history[-13])
            torch.testing.assert_close(env.rgb, image)
        else:
            torch.testing.assert_close(history[-13], previous[-3])
        previous = history.clone()
        state = env.observe()[0]
        measured = (history[-2]+history[-3])/2
        torch.testing.assert_close(state[:, :6]/ANGLE_SCALE+env.origin, measured[:, env.joints])
        velocity = wp.to_torch(lag.v)
        torch.testing.assert_close(state[:, 6:12]*4, ((velocity[-2]+velocity[-3])/2)[:, env.dof])
    assert not torch.equal(image, env.rgb)
    env.reset()
    torch.testing.assert_close(wp.to_torch(lag.q), env.q.expand_as(history))
    assert not wp.to_torch(lag.v).any()


def test_timing_rng_and_drop():
    env = LiftEnv(config(["lift.worlds=64", "lift.latency.enabled=true", "lift.dr.scale=1",
                        "lift.latency.drop_probability=0.5"]))
    lag = env.latency
    samples = []
    for _ in range(2):
        lag.seed(1101)
        env.reset()
        old = env.rgb.clone()
        command = lag.command.clone()
        env.step(torch.ones_like(env.actions))
        assert lag.dropped.any() and (~lag.dropped).any()
        torch.testing.assert_close(env.rgb[lag.dropped], old[lag.dropped])
        assert not torch.equal(env.rgb[~lag.dropped], old[~lag.dropped])
        torch.testing.assert_close(lag.command, command)
        assert command.std() > 0 and .75 <= command.min() and command.max() <= 3
        assert 5 <= lag.age.min() < lag.age.max() <= 12
        assert .3 <= lag.encoder.min() < lag.encoder.max() <= 1.5
        samples.append((lag.age.clone(), lag.encoder, command, lag.dropped))
        env.step(torch.zeros_like(env.actions))
        assert not torch.equal(samples[-1][0], lag.age)
    torch.testing.assert_close(*samples)


def test_zero_delay_and_applied_controls():
    cfg = config(["lift.worlds=64", "lift.latency.enabled=true", "lift.horizon=8",
                  "lift.dr.scale=0", "lift.hiwonder.enabled=false",
                  "lift.latency.camera_ms=[0,0]", "lift.latency.encoder_ms=[0,0]",
                  "lift.latency.command_ms=[0,0]", "lift.latency.drop_probability=0"])
    env = LiftEnv(cfg, evaluation=True)
    env.reset()
    env.step(torch.ones_like(env.actions))
    torch.testing.assert_close(wp.to_torch(env.applied), wp.to_torch(env.drive.out))
    torch.testing.assert_close(env.latency.read(env), (env.q[:, env.joints], env.v[:, env.dof]))
    exposed = env.rgb.clone()
    env.render()
    torch.testing.assert_close(exposed, env.rendered)
    cfg.lift.latency.command_ms = [20, 20]
    net = policy(env).eval()
    recorded = rollout(env, net, "live", False, save=True)
    np.testing.assert_array_equal(recorded["ctrl"][-env.steps:], env.applied.numpy())
    assert not np.array_equal(recorded["ctrl"][-env.steps:], env.drive.out.numpy())


@pytest.mark.skipif("WRIST_TEST_SEEDS" not in os.environ, reason="Set WRIST_TEST_SEEDS and WRIST_RUN")
def test_latency_transfer():
    """Same starts, appearance and encoder noise across both weights and timing modes."""
    out = Path(os.environ["WRIST_RUN"])
    seeds = [int(x) for x in os.environ["WRIST_TEST_SEEDS"].split(",")]
    cfg = saved_config(out)
    assert len(set(seeds)) == len(seeds) and not {cfg.lift.seed, cfg.lift.eval_seed}.intersection(seeds)
    summary = {}
    for seed in seeds:
        reference = None
        arrays = {}
        scores = {}
        for enabled in (False, True):
            cfg.lift.eval_seed = seed
            cfg.lift.latency.enabled = enabled
            setup(seed)
            env = LiftEnv(cfg, evaluation=True)
            net = policy(env).eval()
            timing = "delayed" if enabled else "immediate"
            for name in ("initial", "final"):
                net.load_state_dict(torch.load(out/f"{name}.pt", weights_only=True))
                data = rollout(env, net, "live", False, lift="recovery")
                if reference is None:
                    reference = (data["initial"], data["half"])
                np.testing.assert_array_equal(reference[0], data["initial"])
                np.testing.assert_array_equal(reference[1], data["half"])
                assert np.isfinite(data["obs"]).all()
                assert (data["short"] <= data["success"]).all()
                assert (data["final"] <= data["success"]).all()
                key = f"{timing}_{name}"
                summary_row = report(data, slice(None))
                summary_row["count"] = int(data["success"].sum())
                summary_row["n"] = env.n
                scores[key] = summary_row
                for metric in ("success", "short", "final", "hold_time", "floor", "slide_mm", "drop"):
                    arrays[key+"_"+metric] = data[metric]
                print(seed, key, summary_row, flush=True)
            del net, env
        summary[seed] = scores
        np.savez(out/f"transfer_{seed}.npz", **arrays)
    (out/"transfer.json").write_text(json.dumps(summary, indent=2)+"\n")


@pytest.mark.skipif("WRIST_RUN" not in os.environ, reason="Set WRIST_RUN for the timing sweep")
def test_timing_sources():
    """Isolate one delay at a time using pre-fine-tuning weights and validation starts."""
    out = Path(os.environ["WRIST_RUN"])
    cfg = saved_config(out)
    setup(cfg.lift.eval_seed)
    lag = cfg.lift.latency
    assert lag.enabled
    camera, encoder, command = list(lag.camera_ms), list(lag.encoder_ms), list(lag.command_ms)
    drop = lag.drop_probability
    zero = [0, 0]
    env = LiftEnv(cfg, evaluation=True)
    net = policy(env).eval()
    net.load_state_dict(torch.load(out/"initial.pt", weights_only=True))
    summary = {}
    for label, cam, enc, act, prob in [
        ("immediate", zero, zero, zero, 0),
        ("camera", camera, zero, zero, 0),
        ("encoder", zero, encoder, zero, 0),
        ("command", zero, zero, command, 0),
        ("drops", zero, zero, zero, drop),
        ("all", camera, encoder, command, drop),
    ]:
        lag.camera_ms, lag.encoder_ms, lag.command_ms, lag.drop_probability = cam, enc, act, prob
        data = rollout(env, net, "live", False, lift="recovery")
        if label == "immediate":
            initial = data["initial"]
        np.testing.assert_array_equal(initial, data["initial"])
        summary[label] = report(data, slice(None))
        print(label, summary[label], flush=True)
    (out/"timing_sources.json").write_text(json.dumps(summary, indent=2)+"\n")
