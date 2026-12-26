"""Contracts for the language-only desk study. No encoder download needed."""

import numpy as np
import pytest
import torch

from mini_workbench.language_desk import MARK_START, RADIUS, contact, near, reset
from mini_workbench.language_goals import (
    ALIAS,
    ATOMIC,
    COLORS,
    GOALS,
    ITEMS,
    MARKS,
    NOVEL,
    PROMPTS,
    REVISION,
    SEEN,
    TEXT_DIM,
    load_cache,
)
from mini_workbench.language_study import evaluate, probes
from mini_workbench.language_train import TRAIN, Policy, Setting, gradient_loss, sample


def test_zero_shot_splits():
    train = set(torch.cat(list(TRAIN.values())).tolist())
    assert train == {i for i, g in enumerate(GOALS) if g.split == "train"}
    strings = set(PROMPTS[list(train), : len(SEEN)].flat)
    assert len(strings) == len(train) * len(SEEN)
    for level, _, style, pool, variants in probes():
        if level == "L0":
            assert set(pool.tolist()) <= train
            continue
        if level in ("L2", "L3"):
            assert set(pool.tolist()).isdisjoint(train)
        if style != "implicit":
            assert strings.isdisjoint(PROMPTS[pool.tolist()][:, list(variants)].flat)
    assert set(NOVEL).isdisjoint(SEEN) and ALIAS not in SEEN
    for color, shape in ITEMS:
        targets = {
            g.mark
            for g in GOALS
            if g.verb == "place" and g.color == color and g.shape == shape and g.split == "train"
        }
        assert len(targets) == len(MARKS) - 1
    for joint in (False, True):
        ids, variants = sample(joint)
        assert set(ids.tolist()) <= train
        assert set(variants.tolist()) <= set(SEEN)
        assert joint or all(GOALS[i].verb in ATOMIC for i in ids)


def test_cache_rejects_wrong_grammar(tmp_path):
    path = tmp_path / "stale.npz"
    np.savez(
        path, prompts=PROMPTS[::-1], vectors=np.zeros((*PROMPTS.shape, TEXT_DIM)), revision=REVISION
    )
    with pytest.raises(ValueError, match="Stale"):
        load_cache(path)


def test_latch_and_pick_follow_the_site_after_permutation():
    torch.manual_seed(123)
    ids = torch.arange(len(GOALS)).repeat(8)
    desk = reset(ids)
    assert torch.all(torch.cdist(desk.scene.xy, desk.scene.xy).sort().values[:, :, 1] > 2 * RADIUS)
    rows = torch.where(desk.two_moves)[0]
    after = desk.advance(rows)
    place = torch.tensor([GOALS[i].verb == "place" for i in ids[rows]])
    assert after.holding.equal(place)
    assert not after.closed[~place].any()
    assert after.closed[place].equal(desk.scene.closed[rows[place]])
    assert (after.features.sum(-1) == 0).sum(1).equal(place.long())
    for i, row in enumerate(rows):
        g = GOALS[ids[row]]
        item = desk.first[row] if place[i] else desk.second[row]
        match = near(desk.scene.xy[row], item[:2])
        assert match.sum() == 1
        features = desk.scene.features[row]
        assert features[match, g.color] and features[match, len(COLORS) + g.shape]
        assert features[:, g.color].sum() == features[:, len(COLORS) + g.shape].sum() == 2
        if place[i]:
            assert not (desk.scene.closed[row] and features[match, -1])
            tray = features[:, MARK_START + g.mark].bool()
            assert near(desk.second[row], after.xy[i, tray]).all()
        else:
            assert features[match, -1] and desk.scene.closed[row]
            assert near(desk.first[row], desk.scene.xy[row, features[:, -2].bool()]).all()
    # A shortcut to the final site and a held delivery must both fail.
    assert not contact(desk.second[rows], desk.first[rows])[0].any()
    wrong = desk.second[rows].clone()
    wrong[:, 2].neg_()
    assert not contact(wrong, desk.second[rows])[0].any()


@pytest.mark.parametrize("fusion,preview", [("concat", False), ("film", False), ("concat", True)])
def test_flat_policy_gradient_and_permutation(fusion, preview):
    torch.manual_seed(3)
    model = Policy(Setting(fusion, True, 0.15, preview=preview))
    vectors = torch.randn(*PROMPTS.shape, TEXT_DIM)
    loss, _ = gradient_loss(model, vectors, True, preview)
    loss.backward()
    assert torch.isfinite(model.project[1].weight.grad).all()
    assert model.project[1].weight.grad.abs().sum() > 0
    model.eval()
    scene = reset(torch.arange(len(GOALS))).scene
    actions = model(scene, vectors[:, 0])
    scene.features = scene.features.flip(1)
    scene.xy = scene.xy.flip(1)
    torch.testing.assert_close(actions, model(scene, vectors[:, 0]))


def test_evaluation_frozen_and_counts_partition_failures(monkeypatch):
    monkeypatch.setattr("mini_workbench.language_study.LAYOUTS", 3)
    policy = Policy(Setting("film", False, 0.35))
    before = [p.detach().clone() for p in policy.parameters()]
    counts = evaluate(policy, torch.randn(*PROMPTS.shape, TEXT_DIM))
    for p, old in zip(policy.parameters(), before, strict=True):
        assert p.grad is None and torch.equal(p, old)
    for row in counts:
        if row["style"] == "implicit":
            assert row["paired"] <= row["success"]
            assert 0 <= row["swapped"] <= row["n"]
        attempted = row["n"] if row["verb"] in ATOMIC else row["first"]
        assert row["success"] + row["wrong_jaw"] + row["wrong_site"] == attempted
        assert row["direct"] <= row["n"] - row["first"]


def test_cover_noise_changes_membership_and_preserves_goals():
    from mini_workbench.language_study import swap_cover
    from mini_workbench.language_train import GENERIC

    ids = torch.tensor([i for i, g in enumerate(GOALS) if g.split == "L3"])
    desk = reset(ids)
    before = desk.scene.features.clone()
    goal = desk.second.clone()
    swap_cover(desk.scene)
    assert torch.equal(goal, desk.second)
    assert torch.equal(before[:, :, :-1], desk.scene.features[:, :, :-1])
    assert torch.all((before != desk.scene.features).sum((1, 2)) == 2)
    assert torch.all(desk.scene.features[:, :, -1].sum(1) == 2)
    for i in ids:
        command = GOALS[GENERIC[i]]
        assert command.verb == ("touch" if GOALS[i].verb == "access" else "pick")
        assert (command.color, command.shape) == (GOALS[i].color, GOALS[i].shape)


def test_curriculum_waits_for_atomic_success_and_keeps_rehearsal(monkeypatch):
    from mini_workbench import language_train

    calls = []
    rates = iter((0.0, 1.0, 1.0))

    def probe(policy, vectors):
        atomic = next(rates)
        return {verb: atomic if verb in ATOMIC else 1.0 for verb in TRAIN}

    def record(joint):
        calls.append(joint)
        return sample(joint)

    monkeypatch.setattr(language_train, "monitor", probe)
    monkeypatch.setattr(language_train, "sample", record)
    monkeypatch.setattr(language_train, "CHECK", 1)
    vectors = torch.randn(*PROMPTS.shape, TEXT_DIM)
    _, unlock, _ = language_train.train(Setting("concat", True, 0.15), 12, vectors, 3)
    assert unlock == 2
    assert calls == [False, False, True]
    ids, _ = sample(True)
    assert {GOALS[i].verb for i in ids} == set(TRAIN)
