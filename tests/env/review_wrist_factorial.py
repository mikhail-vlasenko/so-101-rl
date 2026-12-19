"""GPU contracts for the matched resolution and memory experiments."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from research.eval_wrist import report, rollout, saved_config
from research.train_wrist import Episode, Policy, Segmentation, policy, setup
from research.wrist import Wrist, config
from research.wrist_ppo import WristPPO


@pytest.mark.parametrize("mode", ["area2", "detail2"])
@pytest.mark.parametrize("gru", [False, True])
def test_continuation(mode, gru):
    cfg = config(["wrist.worlds=32", "wrist.bank_size=256", "wrist.horizon=8",
                  "wrist.ppo.batch=128", "wrist.ppo.epochs=2", "wrist.dr.scale=1",
                  "wrist.latency.enabled=true", "wrist.alignment=true",
                  "wrist.hiwonder.enabled=true", "wrist.hiwonder.samples=1",
                  "wrist.size=64", "wrist.workspace.min_pixels=16",
                  "wrist.input_mode="+mode, "wrist.gru="+str(gru).lower()])
    setup(cfg.wrist.seed)
    env = Wrist(cfg)
    env.reset()
    net = policy(env)
    rgb = env.rgb
    state, critic = env.observe()
    original = config(["wrist.alignment=true"]).wrist
    base = Policy(original, state.shape[1], critic.shape[1]).cuda()
    torch.nn.init.normal_(base.correction.control[-1].weight, std=.1)
    net.initialize(base.state_dict())
    small = torch.nn.functional.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    torch.testing.assert_close(net.mean(rgb, state), base.mean(small, state), atol=2e-4, rtol=.002)
    decoder = Segmentation(net).cuda()
    assert decoder(net, rgb).shape == env.desk.labels.shape == (32, 2, 16, 16)
    learner = WristPPO(net, cfg.wrist.ppo)
    batch, _ = learner.collect(env)
    opt = torch.optim.Adam([*net.parameters(), *decoder.parameters()], lr=.001)
    stats = learner.update(opt, batch, decoder, .12)
    assert torch.isfinite(stats).all() and stats[-1] > 0
    if mode == "detail2":
        assert not torch.equal(net.image[0].weight[:, 0], net.image[0].weight[:, 1])
    if gru:
        assert net.gru.weight_hh_l0.grad.norm() > 0
        x, s = batch["rgb"], batch["state"]
        seq = net(x, s, steps=env.w.horizon)[0]
        actor = Episode(net)
        serial = torch.cat([actor.mean(a, b) for a, b in zip(x.split(env.n), s.split(env.n), strict=True)])
        torch.testing.assert_close(serial, seq, rtol=.002, atol=2e-4)
        fresh = Episode(net).mean(x[-env.n:], s[-env.n:])
        assert (fresh-serial[-env.n:]).abs().mean() > 1e-5


@pytest.mark.skipif("WRIST_FACTOR_ROOT" not in os.environ, reason="requires all four continuations")
@torch.no_grad()
def test_random_desks():
    """Matched full-length audit on a second seed, including the untrained control."""
    root = Path(os.environ["WRIST_FACTOR_ROOT"])
    seed = int(os.environ["WRIST_FACTOR_SEED"])
    reference = None
    results = {}
    for label in ("parent", "32", "64", "32-gru", "64-gru"):
        run = root/("factor-32" if label == "parent" else "factor-"+label)
        cfg = saved_config(run)
        w = cfg.wrist
        assert seed not in (w.seed, w.eval_seed)
        w.eval_seed = seed
        setup(seed)
        env = Wrist(cfg, evaluation=True)
        net = policy(env).eval()
        checkpoint = "initial.pt" if label == "parent" else "final.pt"
        net.load_state_dict(torch.load(run/checkpoint, weights_only=True))
        dest = run/f"audit_{seed}"
        dest.mkdir(exist_ok=True)
        probes = [""]
        if w.gru:
            probes.append("-reset")
        if w.input_mode == "detail2":
            probes.append("-pooled")
        for suffix in probes:
            key = label+suffix
            if suffix == "-pooled":
                # Last probe only. Tied phase weights give precisely the response
                # to a block-averaged image, without modifying the saved model.
                for layer in (net.image[0], net.correction.encoder[0]):
                    phases = layer.weight.unflatten(1, (3, 4))
                    phases.copy_(phases.mean(2, keepdim=True).expand_as(phases))
            data = rollout(env, net, "live", False, lift="recovery", reset_memory=suffix == "-reset")
            if reference is None:
                reference = data["initial"], data["half"]
            np.testing.assert_array_equal(reference[0], data["initial"])
            np.testing.assert_array_equal(reference[1], data["half"])
            results[key] = report(data, slice(None))
            print(key, results[key], flush=True)
            np.savez(dest/(key+".npz"), **{k: v for k, v in data.items() if v.ndim == 1})
        del env, net
    (root/f"factor-audit-{seed}.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
