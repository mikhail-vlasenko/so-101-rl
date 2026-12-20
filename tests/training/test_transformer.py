"""Temporal policy contracts shared by online collection and whole-episode PPO."""
import json

import pytest
import torch
from omegaconf import OmegaConf

from src.policy.checkpoint import load_policy, saved_config
from src.policy.model import Policy
from src.policy.settings import config


def transformer(*overrides):
    return config(["recipe=transformer", *overrides]).lift


def test_recipe_and_checkpoint_compatibility(tmp_path):
    w = transformer()
    staged = config(["recipe=staged"]).lift
    assert w.memory == "transformer"
    assert w.ppo == staged.ppo and w.curriculum == staged.curriculum
    path = tmp_path/"config.yaml"
    OmegaConf.save(w, path, resolve=True)
    net = Policy(w, 24, 45)
    torch.save(net.state_dict(), tmp_path/"final.pt")
    loaded = load_policy(tmp_path)
    assert loaded.memory is loaded.transformer
    assert not any(key.startswith("gru.") for key in loaded.state_dict())
    staged = OmegaConf.create(OmegaConf.to_container(staged, resolve=True))
    del staged.memory, staged.network.heads, staged.network.ff_width
    staged.gru = True
    staged.start = "workspace"
    OmegaConf.save(staged, path, resolve=True)
    old = Policy(saved_config(tmp_path).lift, 24, 45)
    assert old.memory is old.gru
    old.load_state_dict(Policy(config(["recipe=staged"]).lift, 24, 45).state_dict())


@pytest.mark.parametrize("override,message", [
    ("lift.memory=unknown", "Choose lift.memory"),
    ("lift.alignment=false", "requires alignment"),
    ("lift.network.heads=3", "heads dividing"),
])
def test_bad_memory_settings(override, message):
    with pytest.raises(ValueError, match=message):
        Policy(transformer(override), 24, 45)


def test_padded_replay_matches_cached_distributions_and_gradients():
    torch.manual_seed(7)
    w = transformer()
    net = Policy(w, 24, 45)
    # Both residuals start at zero. Exercise attention after they have opened.
    torch.nn.init.normal_(net.readout.weight, std=.02)
    torch.nn.init.normal_(net.spread[-1].weight, std=.02)
    steps = 9
    rgb = torch.rand(steps, 3, w.size, w.size, 3)
    state = torch.randn(steps, 3, 24)
    valid = torch.arange(steps)[:, None] < torch.tensor([2, steps, 6])
    positions = valid.flatten().nonzero().flatten(), valid.numel()
    mean, _, _, _, logstd = net(rgb[valid], state[valid], steps=steps, positions=positions)
    with torch.no_grad():
        actor = net.episode()
        online = [actor.distribution(x, s) for x, s in zip(rgb, state, strict=True)]
        for actual, expected in zip((mean, logstd), zip(*online, strict=True), strict=True):
            torch.testing.assert_close(actual, torch.stack(expected)[valid])
        fresh = net.episode().mean(rgb[-1], state[-1])
        assert not torch.allclose(online[-1][0], fresh)
        torch.testing.assert_close(fresh, net.mean(rgb[-1], state[-1]))
    (mean.square().mean() + logstd.mean()).backward()
    for block in net.memory.blocks:
        for grad in block.qkv.weight.grad.chunk(3):
            assert grad.norm() > 0


@torch.no_grad()
def test_causal_full_context_and_bounded_long_audit():
    torch.manual_seed(17)
    net = Policy(transformer(), 24, 45)
    memory = net.memory
    x = torch.randn(net.sequence, 2, memory.project.in_features)
    expected, _ = memory(x)
    cache = None
    for tick in range(2*net.sequence):
        t = tick % net.sequence
        output, cache = memory(x[t:t+1], cache)
        if tick < net.sequence:
            torch.testing.assert_close(output[0], expected[t])
        for k, v in cache:
            assert k.shape == v.shape
            assert k.size(2) == min(tick+1, net.sequence)
    changed = x.clone()
    changed[1:, 0].neg_()
    actual, _ = memory(changed)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[:, 1], expected[:, 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA wrist simulation")
def test_transformer_ppo_updates_attention(tmp_path):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.evaluation.runner import evaluate
    from src.training.runner import train

    cfg = config(["recipe=transformer", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=8", "lift.ppo.batch=128",
                  "lift.ppo.epochs=2", "lift.updates=2"])
    run = tmp_path/"attention"
    train(run, cfg)
    initial = torch.load(run/"initial.pt", weights_only=True)
    final = torch.load(run/"final.pt", weights_only=True)
    for name in ("transformer.project.weight", "transformer.blocks.0.qkv.weight",
                 "transformer.blocks.1.qkv.weight", "readout.weight", "spread.2.weight"):
        assert torch.isfinite(final[name]).all()
        assert not torch.equal(initial[name], final[name])

    evaluate(run, [], "final.pt", nominal=True)
    metrics, = run.glob("eval*_nominal/metrics.json")
    result = json.loads(metrics.read_text())
    assert result["nominal"] and result["dr_scale"] == result["dynamics"]["scale"] == 0.
    assert result["latency"]["camera_ms"] == [0., 0.]
    assert result["latency"]["drop_probability"] == 0.
    assert saved_config(run).lift.dr.scale == cfg.lift.dr.scale > 0.
    with pytest.raises(ValueError, match="Nominal evaluation"):
        evaluate(run, ["lift.dr.scale=1"], "final.pt", nominal=True)
