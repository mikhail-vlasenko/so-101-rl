"""Visual bonuses, sensor-only PPO and optional drawer segmentation supervision."""
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.training.visual_curiosity import METHODS, SELF_SUPERVISED, VisualCuriosity, episodic_distance


def settings(method):
    cfg = OmegaConf.load(Path("conf/config.yaml")).lift.drawer.curiosity
    cfg.method = method
    return cfg


@pytest.mark.parametrize("mode", SELF_SUPERVISED)
def test_dedicated_encoder_scores_before_fit_and_ignores_padding(mode):
    torch.manual_seed(31)
    cfg = settings("episodic")
    cfg.visual.encoder = mode
    cfg.visual.fit_fraction = 1
    frames = torch.rand(10, 6, 32, 32, 3)
    actions = torch.randn(9, 6, 6)
    valid = torch.ones(9, 6, dtype=torch.bool)
    valid[5:, 1:] = False
    state = torch.get_rng_state()
    cur = VisualCuriosity(cfg, "cpu", 90)
    reference = VisualCuriosity(settings("episodic"), "cpu", 90)
    initial = reference.models["encoder"]
    expected = reference.score(frames[:-1], frames[-1], actions, valid)
    score = cur.score(frames[:-1], frames[-1], actions, valid)
    torch.testing.assert_close(score, expected)
    assert not score[0][~valid].any()
    assert torch.equal(state, torch.get_rng_state())
    assert all(p.grad is None and not p.requires_grad for p in cur.models["target"].parameters())
    assert any(not torch.equal(x, y) for x, y in zip(initial.parameters(), cur.models["encoder"].parameters()))
    for old, new, target in zip(initial.parameters(), cur.models["encoder"].parameters(),
                                cur.models["target"].parameters(), strict=True):
        torch.testing.assert_close(target, old.lerp(new, 1-cfg.visual.ema_decay))
    frames[6:, 1:] = float("nan")
    actions[~valid] = float("nan")
    other = VisualCuriosity(cfg, "cpu", 90)
    torch.testing.assert_close(other.score(frames[:-1], frames[-1], actions.clamp(-1, 1), valid), score)
    torch.testing.assert_close(other.models.state_dict(), cur.models.state_dict())
    # Only inverse dynamics should change the encoder in response to actions.
    zero = VisualCuriosity(cfg, "cpu", 90)
    zero.score(frames[:-1], frames[-1], torch.zeros_like(actions), valid)
    changed = any(not torch.equal(x, y) for x, y in zip(cur.models["encoder"].parameters(),
                                                       zero.models["encoder"].parameters()))
    assert changed == (mode != "contrastive")
    next_bonus, _ = cur.score(frames[:-1], frames[-1], actions, valid)
    assert next_bonus.isfinite().all() and not torch.equal(next_bonus, score[0])


def test_neighbors_are_earlier_in_the_same_episode():
    z = torch.tensor([[0., 1.], [1., 1.], [3., 1.], [0., 1.]]).unsqueeze(-1)
    torch.testing.assert_close(episodic_distance(z, 1),
                               torch.tensor([[1., 0.], [2., 0.], [0., 0.]]))
    torch.testing.assert_close(episodic_distance(z, 2),
                               torch.tensor([[1., 0.], [3., 0.], [1., 0.]]))


@pytest.mark.parametrize("method", METHODS)
def test_visual_scores_mask_padding_and_preserve_rng(method):
    torch.manual_seed(77)
    frames = torch.rand(9, 8, 32, 32, 3)
    actions = torch.rand(8, 8, 6)*4-2
    valid = torch.ones(8, 8, dtype=torch.bool)
    valid[5:, 1:] = False
    cfg = settings(method)
    state = torch.get_rng_state()
    aligned = VisualCuriosity(cfg, "cpu", 20)
    weights = [x.clone() for x in aligned.models.parameters()]
    bonus, raw = aligned.score(frames[:-1], frames[-1], actions, valid)
    assert not bonus[~valid].any() and bonus.max() > 0 and bonus.max() <= cfg.cap
    assert raw.isfinite() and not bonus.requires_grad
    if method in ("icm", "impact", "disagreement"):
        assert not bonus[:cfg.horizon-1].any()
    assert any(not torch.equal(p, q) for p, q in zip(weights, aligned.models.parameters())) == (method != "episodic")
    frames[6:, 1:] = float("nan")
    actions[~valid] = float("nan")
    second = VisualCuriosity(cfg, "cpu", 20)
    again, other = second.score(frames[:-1], frames[-1], actions.clamp(-1, 1), valid)
    torch.testing.assert_close((again, other), (bonus, raw))
    torch.testing.assert_close(aligned.models.state_dict(), second.models.state_dict())
    cfg.shuffle = True
    shuffled, _ = VisualCuriosity(cfg, "cpu", 20).score(frames[:-1], frames[-1], actions, valid)
    torch.testing.assert_close(shuffled[valid].sort().values, bonus[valid].sort().values)
    assert torch.equal(state, torch.get_rng_state())


def test_rnd_scores_arrival_before_fit_and_learns_repeated_images():
    torch.manual_seed(4)
    cfg = settings("rnd")
    cur = VisualCuriosity(cfg, "cpu", 67)
    frames = torch.rand(5, 6, 32, 32, 3)
    commands = torch.zeros(4, 6, 6)
    valid = torch.ones(4, 6, dtype=torch.bool)
    arrivals = frames[1:].flatten(0, 1).permute(0, 3, 1, 2)*2-1
    expected = (cur.encode("student", arrivals)-cur.encode("encoder", arrivals)).square().mean()
    _, first = cur.score(frames[:-1], frames[-1], commands, valid)
    torch.testing.assert_close(first, expected)
    for _ in range(25):
        _, final = cur.score(frames[:-1], frames[-1], commands, valid)
    assert final < first*.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sensor_only_ppo(tmp_path):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.evaluation.runner import evaluate
    from src.policy.model import policy
    from src.policy.settings import config
    from src.sim.env import LiftEnv, setup
    from src.training.ppo import PPO
    from src.training.runner import train

    cfg = config(["recipe=curious", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256",
                  "lift.drawer.curiosity.method=disagreement", "lift.updates=1"])
    env = LiftEnv(cfg)
    net = policy(env)
    setup(15)
    batch, metrics = PPO(net, cfg.lift.ppo).collect(env)
    assert "labels" not in batch
    assert batch["critic"].shape[1] == batch["state"].shape[1]+cfg.lift.network.hidden
    torch.testing.assert_close(batch["critic"][:, :24], batch["state"])
    for method in METHODS:
        setup(15)
        cur = VisualCuriosity(settings(method), "cuda", 15)
        other, stats = PPO(net, cfg.lift.ppo, cur).collect(env)
        torch.testing.assert_close(other["action"], batch["action"])
        # The bonus changes critic targets, but must leave physical outcomes unchanged.
        physical = metrics.keys() - {"explained_variance"}
        torch.testing.assert_close({k: metrics[k] for k in physical}, {k: stats[k] for k in physical})
        assert stats["bonus"] > 0 and all(x.isfinite() for x in stats.values())
        assert not torch.equal(batch["value_target"], other["value_target"])
    out = tmp_path/"sensor"
    cfg.lift.ppo.rehearsal.updates = 2
    cfg.lift.ppo.rehearsal.episodes = 4
    cfg.lift.updates = 2
    train(out, cfg)
    last = json.loads((out/"train.jsonl").read_text().splitlines()[-1])
    assert last["imitation_mse"] >= 0 and last["archive_return"] >= last["return"]
    assert not (out/"segmentation.pt").exists()
    evaluate(out, [], "final.pt", "policy")


def test_drawer_visual_preserves_critic_and_legacy_mask_compatibility(tmp_path):
    from src.policy.checkpoint import saved_config
    from src.policy.model import Policy
    from src.policy.segmentation import Segmentation
    from src.policy.settings import config

    w = config(["recipe=drawer_visual"]).lift
    assert w.drawer.enabled and not w.drawer.sensors_only
    assert w.drawer.curiosity.method == "episodic" and w.drawer.masks == "handle"
    assert w.hiwonder.segmentation_weight == .12 and w.ppo.geometry_weight == 0
    assert not w.ppo.adaptive_spread and w.ppo.noise_rho == .9
    assert w.ppo.init_spread_multiplier == 1.7 and w.init_decoder is None
    parent = Policy(config(["recipe=staged", "lift.ppo.adaptive_spread=false"]).lift, 24, 48)
    child = Policy(w, 24, 51)
    child.initialize(parent.state_dict(), spread_multiplier=w.ppo.init_spread_multiplier)
    torch.testing.assert_close(child.logstd.exp(), 1.7*parent.logstd.exp())
    inputs = torch.randn(4, 48)
    extended = torch.cat((inputs[:, :-8], torch.randn(4, 3), inputs[:, -8:]), 1)
    torch.testing.assert_close(child.critic(extended), parent.critic(inputs))
    assert child.mask_channels == 4
    del w.drawer.masks
    del w.drawer.object
    OmegaConf.save(w, tmp_path/"config.yaml")
    saved = saved_config(tmp_path).lift
    assert saved.drawer.object == "sponge"
    legacy = Policy(saved, 24, 51)
    legacy.load_state_dict(child.state_dict())
    Segmentation(legacy).load_state_dict(Segmentation(parent).state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_drawer_masks_are_visible_only_and_never_actor_inputs(tmp_path, request):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.evaluation.runner import evaluate
    from src.policy.model import Policy, policy
    from src.policy.segmentation import Segmentation
    from src.policy.settings import config
    from src.sim.env import LiftEnv, setup
    from src.tasks import drawer
    from src.training.runner import train

    precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(precision))
    frames, labels, actions = [], [], []
    for mode, channels in (("lift", 2), ("tray", 3), ("handle", 4)):
        cfg = config(["recipe=drawer_visual", "lift.worlds=16", "lift.bank_size=256",
                      "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256",
                      "lift.updates=1", f"lift.drawer.masks={mode}"])
        setup(91)
        env = LiftEnv(cfg)
        # Graph capture advances the renderer beyond the initial exposure.
        env.reset()
        net = policy(env)
        frames.append(env.rgb.clone())
        labels.append(env.desk.labels.clone())
        actions.append(net.mean(env.rgb, env.observe()[0]).detach())
        assert labels[-1].shape == (16, channels, 16, 16)
        assert labels[-1].sum(1).max() <= 1
        assert not labels[-1][:, 0].any()
        assert Segmentation(net).cuda()(net, env.rgb).shape == labels[-1].shape
    for i in (1, 2):
        torch.testing.assert_close(frames[0], frames[i])
        torch.testing.assert_close(actions[0], actions[i])
        torch.testing.assert_close(labels[0], labels[i][:, :2])
    torch.testing.assert_close(labels[1][:, 2], labels[2][:, 2:].sum(1))
    ids = env.workspace.seg[..., 0]
    pull = torch.tensor([env.model.geom(n).id for n in ("pull_bar", "pull_left", "pull_right")],
                        device=ids.device, dtype=ids.dtype)
    pixels = torch.isin(ids, pull).sum(1)
    assert pixels.min() > 0
    samples = (2*env.desk.scale*env.desk.cfg.samples)**2
    torch.testing.assert_close(labels[2][:, 3].sum((1, 2))*samples, pixels.float())

    state, critic = env.observe()
    lift = config(["recipe=staged", "lift.ppo.adaptive_spread=false"]).lift
    parent = Policy(lift, state.size(1), critic.size(1)-drawer.EXTRA)
    torch.save(parent.state_dict(), tmp_path/"parent.pt")
    cfg.lift.init_checkpoint = str(tmp_path/"parent.pt")
    run = tmp_path/"drawer"
    train(run, cfg)
    row = json.loads((run/"train.jsonl").read_text())
    assert row["bonus"] > 0 and row["segmentation_loss"] > 0 and "geometry_loss" not in row
    cfg.lift.init_checkpoint = str(run/"final.pt")
    cfg.lift.init_decoder = str(run/"segmentation.pt")
    cfg.lift.ppo.init_spread_multiplier = 1.
    cfg.lift.drawer.curiosity.method = "none"
    train(tmp_path/"continued", cfg)
    evaluate(tmp_path/"continued", [], "final.pt", "policy")


def test_policy_neighbors_use_one_detached_snapshot_per_rollout():
    from src.policy.model import Policy
    from src.policy.settings import config

    w = config(["recipe=drawer_visual"]).lift
    net = Policy(w, 24, 51)
    frames = torch.rand(12, 32, 32, 3)
    encoders = {}
    for mode in ("live", "ema", "frozen"):
        cfg = settings("episodic")
        cfg.visual.encoder = mode
        encoders[mode] = VisualCuriosity(cfg, "cpu", 77, net).wrist
    original = encoders["live"].encode(frames, 6)
    assert not original.requires_grad
    for cnn in encoders.values():
        torch.testing.assert_close(cnn.encode(frames, 6), original)
    with torch.no_grad():
        net.image[0].weight.add_(0.1)
    frozen = encoders["frozen"].encode(frames, 6)
    live = encoders["live"].encode(frames, 6)
    encoders["ema"].sync()
    ema = encoders["ema"].encode(frames, 6)
    torch.testing.assert_close(frozen, original)
    assert 0 < (ema-frozen).norm() < (live-frozen).norm()
    torch.testing.assert_close(ema.norm(dim=1), torch.full((len(frames),), cfg.visual.features**.5))
    assert all(p.requires_grad for p in net.parameters())
