"""Sensor-only exploration, including the terminal image and optimizer boundary."""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.visual_curiosity import METHODS, VisualCuriosity, episodic_distance


def settings(method):
    cfg = OmegaConf.load(Path("conf/config.yaml")).lift.drawer.curiosity
    cfg.method = method
    return cfg


def test_visual_drawer_recipe_matches_the_published_trial():
    pytest.importorskip("mujoco_warp")
    from src.lift_env import config

    run = config(["+recipe=curious", "lift.ppo.init_spread_multiplier=1.7",
                  "lift.drawer.experiment=visual-episodic-splitPriv",
                  "lift.drawer.curiosity.method=episodic", "lift.drawer.sensors_only=false",
                  "lift.hiwonder.segmentation_weight=0.12", "lift.drawer.masks=handle"])
    recipe = config(["+recipe=drawer_visual"])
    assert OmegaConf.to_container(recipe.lift, resolve=True) == OmegaConf.to_container(run.lift, resolve=True)


def test_reward_classes_ignore_padding_and_scale():
    pytest.importorskip("torchrl")
    from src.ppo import reward_categories

    rewards = torch.tensor([-4., -1., 0., 1., 6., 0., 0., 0.])
    live = torch.arange(len(rewards)) < 5
    expected = torch.tensor([0, 1, 1, 1, 2])
    for r in (rewards, 2*rewards+4):
        torch.testing.assert_close(reward_categories(r, live)[live], expected)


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
    bonus, raw = aligned.score(frames[:-1], frames[-1], actions, valid, "native")
    assert not bonus[~valid].any() and bonus.max() > 0 and bonus.max() <= cfg.cap
    assert raw.isfinite() and not bonus.requires_grad
    if method in ("icm", "impact", "disagreement"):
        assert not bonus[:cfg.horizon-1].any()
    assert any(not torch.equal(p, q) for p, q in zip(weights, aligned.models.parameters())) == (method != "episodic")
    frames[6:, 1:] = float("nan")
    actions[~valid] = float("nan")
    second = VisualCuriosity(cfg, "cpu", 20)
    again, other = second.score(frames[:-1], frames[-1], actions.clamp(-1, 1), valid, "native")
    torch.testing.assert_close((again, other), (bonus, raw))
    torch.testing.assert_close(aligned.models.state_dict(), second.models.state_dict())
    cfg.shuffle = True
    shuffled, _ = VisualCuriosity(cfg, "cpu", 20).score(frames[:-1], frames[-1], actions, valid, "native")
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
    _, first = cur.score(frames[:-1], frames[-1], commands, valid, "native")
    torch.testing.assert_close(first, expected)
    for _ in range(25):
        _, final = cur.score(frames[:-1], frames[-1], commands, valid, "native")
    assert final < first*.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sensor_only_ppo(tmp_path):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.lift_env import config, LiftEnv
    from src.ppo import PPO
    from src.train import policy, setup, train
    from src.eval import evaluate

    cfg = config(["+recipe=curious", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256",
                  "lift.drawer.curiosity.method=disagreement", "lift.updates=1"])
    env = LiftEnv(cfg)
    net = policy(env)
    cfg.lift.ppo.predict_reward = .1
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
        torch.testing.assert_close(other["reward_class"], batch["reward_class"])
        torch.testing.assert_close(metrics, stats[:-2])
        assert stats[-2] > 0 and stats.isfinite().all()
        assert not torch.equal(batch["value_target"], other["value_target"])
    out = tmp_path/"sensor"
    cfg.lift.ppo.rehearsal.updates = 2
    cfg.lift.ppo.rehearsal.episodes = 4
    cfg.lift.updates = 2
    train(out, cfg)
    assert not (out/"segmentation.pt").exists()
    evaluate(out, [], "final.pt", "policy")
    cfg.lift.init_checkpoint = str(out/"final.pt")
    cfg.lift.drawer.freeze_encoders = True
    fixed = tmp_path/"frozen"
    train(fixed, cfg)
    start = torch.load(fixed/"initial.pt", weights_only=True)
    final = torch.load(fixed/"final.pt", weights_only=True)
    for key in start:
        if key.startswith(("image.", "correction.encoder.")):
            assert torch.equal(start[key], final[key])
    assert not torch.equal(start["readout.weight"], final["readout.weight"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_drawer_masks_are_visible_only_and_never_actor_inputs(tmp_path):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.lift_env import config, LiftEnv
    from src.train import policy, setup, train, Segmentation
    from src.eval import evaluate

    frames, labels, actions = [], [], []
    for mode, channels in (("lift", 2), ("tray", 3), ("handle", 4)):
        cfg = config(["+recipe=curious", "lift.worlds=16", "lift.bank_size=256",
                      "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256",
                      "lift.hiwonder.segmentation_weight=0.12", "lift.updates=1",
                      f"lift.drawer.masks={mode}", "lift.drawer.curiosity.method=episodic"])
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
    torch.testing.assert_close(labels[2][:, 3].sum((1, 2))*16, pixels.float())
    for sensor in (True, False):
        cfg.lift.drawer.sensors_only = sensor
        out = tmp_path/str(sensor)
        train(out, cfg)
        assert (out/"segmentation.pt").is_file()
        evaluate(out, [], "final.pt", "policy")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_critic_keeps_the_actor_and_bonus_blind(tmp_path):
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torchrl")
    from src.lift_env import config, LiftEnv
    from src.ppo import PPO
    from src.train import policy, setup, train
    from src.eval import evaluate

    cfg = config(["+recipe=curious", "lift.worlds=16", "lift.bank_size=256",
                  "lift.horizon=8", "lift.episode_ticks=16", "lift.ppo.batch=256",
                  "lift.drawer.curiosity.method=episodic", "lift.updates=1"])
    env = LiftEnv(cfg)
    original = policy(env)
    cfg.lift.drawer.raw_critic = True
    with pytest.raises(ValueError, match="Raw physics"):
        policy(env)
    cfg.lift.drawer.sensors_only = False
    net = policy(env)
    net.initialize(original.state_dict())
    state, _ = env.observe()
    expected = torch.cat((state, env.q, env.v, state.new_zeros(env.n, 1)), 1)
    torch.testing.assert_close(env.raw_value_inputs(state), expected)
    trajectories = []
    for model in (original, net):
        setup(91)
        bonus = VisualCuriosity(settings("episodic"), "cuda", 15)
        trajectories.append(PPO(model, cfg.lift.ppo, bonus).collect(env))
    (before, stats), (after, other) = trajectories
    torch.testing.assert_close(before["action"], after["action"])
    torch.testing.assert_close(stats, other)
    assert after["critic"].shape[1] == expected.shape[1]
    ticks = torch.arange(env.limit, device="cuda").repeat_interleave(env.n)/env.limit
    torch.testing.assert_close(after["critic"][:, -1], ticks)
    out = tmp_path/"raw"
    train(out, cfg)
    evaluate(out, [], "final.pt", "policy")
