"""CPU checks for dense goal conditioning, spatial queries, mid-episode switches and sparse chains."""
import json
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest
import torch

from src.metrics.schema import run_config
from src.policy.checkpoint import load_policy
from src.policy.instruction import encode_goals, mask_channels, phrase, uses_controls, uses_pair
from src.policy.model import Policy
from src.policy.segmentation import Segmentation
from src.policy.settings import config
from src.workbench.chains import CHAINS, resolve_chains
from src.workbench.world import Goal


def test_phrases_and_cached_dense_embeddings(tmp_path):
    goals = (
        Goal("hold", "sponge"),
        Goal("inside", "brick", "left"),
        Goal("open", "drawer"),
        Goal("high", "switch"),
        CHAINS["switch_drawer_sponge_left"],
    )
    phrases = [phrase(g) for g in goals]
    assert phrases == [
        "lift and hold the sponge",
        "put the brick in the left tray",
        "open the drawer",
        "flip the switch up",
        "flip the switch up, open the drawer, then put the sponge in the left tray",
    ]
    # Prepopulate a local bge_small cache so encode_goals works offline without transformers.
    torch.manual_seed(0)
    raw = {text: torch.randn(384).tolist() for text in phrases}
    (tmp_path / "bge_small.json").write_text(json.dumps(raw))
    emb = encode_goals(goals, mode="bge_small", cache_dir=tmp_path)
    assert emb.shape == (len(goals), 384)
    torch.testing.assert_close(emb.norm(dim=-1), torch.ones(len(goals)), atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match="dense goal_encoder"):
        encode_goals(goals, mode="bits")


def test_recipes_have_valid_batch_divisibility_and_wandb_filters():
    for name, expected_study, expected_goals in (
        ("interactions_dense", "interactions", 10),
        ("chains_sparse", "chains", len(CHAINS)),
    ):
        w = config([f"recipe={name}"]).lift
        assert w.sort.study == expected_study
        assert w.sort.goal_encoder == "bge_small"
        assert w.network.goal_vision == "queries"
        assert w.network.goal_skip is True
        assert w.network.goal_embed == 32
        assert w.ppo.done_weight > 0
        assert w.curiosity.method == "rnd_bn_gated"
        assert w.worlds % (2 * expected_goals) == 0
        assert w.ppo.batch % w.episode_ticks == 0
        assert (w.worlds * w.episode_ticks) % w.ppo.batch == 0
        assert mask_channels(w.sort) == 6
        assert uses_pair(w) and uses_controls(w)
        raw = OmegaConf.to_container(w, resolve=True)
        raw.update(critic_init="scratch", hardware="NVIDIA L4")
        cfg = run_config(raw)
        assert cfg["task"] == "sort"
        assert cfg["experiment"] == expected_study
        assert cfg["segmentation"] == "interactions"
        assert cfg["goal_encoder"] == "bge_small"
        assert cfg["goal_vision"] == "queries"
        assert cfg["goal_skip"] is True
        assert cfg["done_supervision"] is True
        assert cfg["exploration"] == "rnd_bn_gated"


def test_queries_and_skip_match_online_replay_handle_prompt_switch_and_roundtrip(tmp_path):
    torch.manual_seed(11)
    w = config(["recipe=interactions_dense", "lift.episode_ticks=4", "lift.horizon=2",
                "lift.ppo.batch=8", "lift.ppo.epochs=1"]).lift
    goal_dim = 384
    motor_dim = 24
    state_dim = motor_dim + goal_dim
    critic_dim = state_dim + 15 + 9
    net = Policy(w, state_dim, critic_dim, goal_dim=goal_dim)
    assert net.queries is not None and net.goal_proj is not None and net.done is not None
    decoder = Segmentation(net)

    steps, worlds = 4, 2
    rgb = torch.rand(steps, worlds, w.size, w.size, 3)
    motor = torch.randn(steps, worlds, motor_dim)
    g1 = torch.nn.functional.normalize(torch.randn(1, worlds, goal_dim), dim=-1).expand(steps, -1, -1)
    g2 = torch.nn.functional.normalize(torch.randn(1, worlds, goal_dim), dim=-1).expand(steps, -1, -1)
    # World 0 switches prompt at tick 2 (mid-episode, GRU state preserved).
    goal_seq = g1.clone()
    goal_seq[2:, 0] = g2[2:, 0]
    state = torch.cat((motor, goal_seq), dim=-1)
    valid = torch.tensor([
        [True, True],
        [True, True],
        [True, True],
        [True, False],
    ])
    live = valid.flatten().nonzero().flatten()
    positions = live, valid.numel()

    with torch.no_grad():
        ep = net.episode()
        online_mean, online_std, online_done = [], [], []
        for t in range(steps):
            m, ls = ep.distribution(rgb[t], state[t])
            online_mean.append(m)
            online_std.append(ls)
            online_done.append(ep.done_prob.clone())
        # Compacted sequence replay matches online causal execution exactly.
        mean, outputs, _, _, logstd, logits = net.forward_prepared(
            net.prepare(rgb.flatten(0, 1)[live]), state.flatten(0, 1)[live],
            steps=steps, positions=positions, decoder=decoder,
        )
        torch.testing.assert_close(mean, torch.stack(online_mean).flatten(0, 1)[live])
        torch.testing.assert_close(logstd, torch.stack(online_std).flatten(0, 1)[live])
        done_p = net.done_logit(outputs, state.flatten(0, 1)[live]).sigmoid()
        torch.testing.assert_close(done_p, torch.stack(online_done).flatten(0, 1)[live])
        assert logits.shape == (len(live), 6, 16, 16)

        # Prompt switch at tick 2 changes tick 2+ on world 0 without affecting ticks 0..1.
        unswitched = torch.cat((motor, g1), dim=-1)
        m_plain = net(rgb.flatten(0, 1), unswitched.flatten(0, 1), steps=steps)[0].view(steps, worlds, 6)
        m_switch = net(rgb.flatten(0, 1), state.flatten(0, 1), steps=steps)[0].view(steps, worlds, 6)
        torch.testing.assert_close(m_plain[:2, 0], m_switch[:2, 0])
        assert not torch.allclose(m_plain[2, 0], m_switch[2, 0])
        torch.testing.assert_close(m_plain[:, 1], m_switch[:, 1])

        # Save + load_policy round-trip preserves exact outputs.
        saved_cfg = OmegaConf.to_container(w, resolve=True)
        saved_cfg["goal_dim"] = goal_dim
        OmegaConf.save(saved_cfg, tmp_path / "config.yaml")
        torch.save(net.state_dict(), tmp_path / "final.pt")
        restored = load_policy(tmp_path)
        torch.testing.assert_close(
            restored(rgb.flatten(0, 1), state.flatten(0, 1), steps=steps)[0],
            m_switch.flatten(0, 1),
        )

    # Gradients reach goal_proj, spatial queries, CNN, GRU, actor, done, and segmentation.
    mean, outputs, _, _, _, logits = net.forward_prepared(
        net.prepare(rgb.flatten(0, 1)[live]), state.flatten(0, 1)[live],
        steps=steps, positions=positions, decoder=decoder,
    )
    loss = mean.square().mean() + net.done_logit(outputs, state.flatten(0, 1)[live]).square().mean() + logits.square().mean()
    loss.backward()
    for mod in (net.goal_proj, net.queries.query, net.queries.out[0], net.image[0],
                net.gru, net.actor[0], net.done, decoder.decoder[0]):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())

    # Atomic interactions_dense weights transfer with zero shape changes into chains_sparse.
    w_chain = config(["recipe=chains_sparse"]).lift
    chain_net = Policy(w_chain, state_dim, critic_dim, goal_dim=goal_dim)
    assert chain_net.initialize(net.state_dict()) == "transfer"

    # Actor weights transfer even when a downstream task expands the privileged critic width.
    wider_critic_net = Policy(w_chain, state_dim, critic_dim + 14, goal_dim=goal_dim)
    assert wider_critic_net.initialize(net.state_dict()) == "scratch"
    torch.testing.assert_close(
        wider_critic_net(rgb.flatten(0, 1), state.flatten(0, 1), steps=steps)[0],
        m_switch.flatten(0, 1),
    )


def test_goal_conditioning_requires_goal_dim():
    w = config(["recipe=staged", "lift.network.goal_skip=true"]).lift
    with pytest.raises(ValueError, match="goal_dim"):
        Policy(w, 24, 51, goal_dim=0)


def test_chain_resolution_validates_names():
    chains, names = resolve_chains(["switch_then_drawer", "switch_drawer_sponge_left"])
    assert names == ["switch_then_drawer", "switch_drawer_sponge_left"]
    assert len(chains[0]) == 2 and len(chains[1]) == 3
    with pytest.raises(ValueError, match="Unknown Workbench chains"):
        resolve_chains(["nonexistent_chain"])
    with pytest.raises(ValueError, match="at least one chain"):
        resolve_chains([])


def test_everyday_requests_are_disjoint_and_composition_is_withheld():
    from src.policy.instruction import phrasings
    from src.workbench.sort import vocabulary

    w = config(["recipe=tabletop"]).lift
    goals, names, allowed = vocabulary(w.sort)
    assert len(goals) == 28 and [names[i] for i in range(len(goals)) if i not in allowed] == ["eraser_right"]
    assert w.worlds % (2*len(allowed)) == 0
    assert w.ppo.batch % w.episode_ticks == 0 and w.worlds*w.episode_ticks % w.ppo.batch == 0
    all_texts = set()
    for goal in (*goals, *CHAINS.values()):
        bank = phrasings(goal)
        assert len(set(bank)) == len(bank) == 12
        assert not all_texts.intersection(bank)
        all_texts.update(bank)
        for text in bank:
            for step in goal if isinstance(goal, tuple) else (goal,):
                assert step.subject in text
                if step.destination:
                    assert step.destination in text


def test_unified_workbench_spec_supports_custom_knobs_and_legacy_configs():
    from src.policy.workbench_spec import resolve_workbench
    from src.workbench.vocabulary import vocabulary

    # Legacy study-only config dicts without explicit scene fields resolve identically.
    legacy = resolve_workbench({"study": "tabletop", "holdout": "eraser_right"})
    assert legacy.objects == ("sponge", "brick", "charger", "eraser", "pad", "carton")
    assert legacy.layout == "bank" and legacy.fixtures and legacy.touch and not legacy.crushable_carton
    assert legacy.mask_channels == 10 and legacy.segmentation_label == "six_objects"

    # Custom subset without changing study: 4 objects, no touch, loaded_drop enabled.
    w = config([
        "recipe=tabletop",
        "lift.sort.objects=[sponge,brick,charger,eraser]",
        "lift.sort.touch=false",
        "lift.sort.loaded_drop=true",
        "lift.sort.holdout=null",
    ]).lift
    spec = resolve_workbench(w.sort)
    assert spec.objects == ("sponge", "brick", "charger", "eraser")
    assert spec.mask_channels == 8 and spec.segmentation_label == "4_objects"
    goals, names, allowed = vocabulary(w.sort)
    # 4*(hold+left+right) + 4 fixtures + 2 drops = 18 goals, all allowed.
    assert len(goals) == len(allowed) == 18
    assert not any(g.relation == "touch" for g in goals)
    assert names[-2:] == ["drop_left", "drop_right"]

    # Invalid combinations fail loud.
    with pytest.raises(ValueError, match="start with 'sponge'"):
        resolve_workbench({"direct": True, "objects": ["brick", "sponge"]})
    with pytest.raises(ValueError, match="layout=bank"):
        resolve_workbench({"direct": True, "objects": ["sponge", "brick", "charger"], "layout": "jitter"})
    with pytest.raises(ValueError, match="at least three objects"):
        resolve_workbench({"direct": True, "objects": ["sponge", "brick"], "fixtures": True, "layout": "bank"})


def test_stack_and_loaded_stack_vocabulary_and_disjoint_phrasings():
    from src.policy.instruction import NOUNS, phrasings
    from src.workbench.vocabulary import goal_vectors, vocabulary

    w = config([
        "recipe=tabletop",
        "lift.sort.stack=true",
        "lift.sort.loaded_stack=true",
        "lift.sort.loaded_drop=true",
        "lift.sort.holdout=null",
    ]).lift
    goals, names, allowed = vocabulary(w.sort)
    # 6*(hold+left+right+touch) + 4 fixtures + 2 drops + 30 stacks + 6 loaded_stacks = 66
    assert len(goals) == len(allowed) == 66
    assert "brick_on_sponge" in names and "sponge_on_brick" in names
    assert "drop_on_sponge" in names and "drop_on_carton" in names

    seen = set()
    for goal in goals:
        bank = phrasings(goal)
        assert len(set(bank)) == len(bank) == 12
        assert not seen.intersection(bank)
        seen.update(bank)
        if goal.relation == "on":
            a = NOUNS.get(goal.subject, goal.subject)
            b = NOUNS.get(goal.destination, goal.destination)
            for text in bank:
                assert a in text and b in text
        elif goal.relation == "stack_drop":
            b = NOUNS.get(goal.destination, goal.destination)
            for text in bank:
                assert b in text

    # Stack tasks require a dense goal encoder (not bits).
    w_bits = config(["recipe=interactions", "lift.sort.stack=true"]).lift
    g_bits, _, _ = vocabulary(w_bits.sort)
    with pytest.raises(ValueError, match="dense encoder"):
        goal_vectors(w_bits, g_bits)
