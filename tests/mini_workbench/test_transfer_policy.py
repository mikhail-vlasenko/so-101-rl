"""Sequence replay, training split and credit-assignment contracts."""

import numpy as np
import pytest
import torch

from mini_workbench.transfer.actor import Actor, Recipe, bank
from mini_workbench.transfer.adapt import advantages
from mini_workbench.transfer.commands import OMISSIONS, PROMPTS, SIDE_TASKS, TRAIN_FORMS
from mini_workbench.transfer.learn import train_ids
from mini_workbench.transfer.phrases import HELD, LABELS, sentences, words
from mini_workbench.transfer.sensors import MOTOR


def test_no_withheld_placement_or_test_syntax_in_training():
    assert len(set(PROMPTS.flat)) == PROMPTS.size
    for omit in OMISSIONS:
        recipe = Recipe(omit=omit)
        train = train_ids(recipe)
        assert set(train) == set(SIDE_TASKS) - {omit}
        assert set(PROMPTS[train, :TRAIN_FORMS].flat).isdisjoint(PROMPTS[omit])
    assert np.all(HELD[::2] == HELD[1::2])
    assert np.array_equal(LABELS[::2, :2], LABELS[1::2, 2:4])
    assert np.array_equal(LABELS[::2, 4], LABELS[1::2, 4])
    prompts = sentences(True)
    assert len(set(prompts.flat)) == prompts.size
    tokens = np.sort(words(prompts), axis=-1)
    np.testing.assert_array_equal(tokens[::2], tokens[1::2])


@pytest.mark.parametrize("memory", ["none", "gru", "stack", "map", "trays", "transformer"])
@pytest.mark.parametrize("fusion", ["dual", "attention", "film", "object", "roles", "late"])
def test_sequence_matches_streaming(memory, fusion):
    torch.manual_seed(137)
    recipe = Recipe(fusion=fusion, memory=memory)
    codes = bank(recipe)
    net = Actor(recipe, codes.shape[-1])
    x = torch.randn(3, 8, 4, 3)
    motors = torch.randn(3, 8, MOTOR)
    text = codes[:3, 0]
    full = net(x, motors, text, None)[0]
    stream = []
    state = None
    for i in range(8):
        output, state, _ = net(x[:, i : i + 1], motors[:, i : i + 1], text, state)
        stream.append(output)
    torch.testing.assert_close(full, torch.cat(stream, 1), atol=2e-6, rtol=1e-5)


def test_sparse_credit_and_padding():
    live = torch.tensor([[True, True, False], [True, True, True]])
    empty = advantages(torch.zeros_like(live, dtype=torch.float), live)
    assert not empty.any()
    adv = advantages(torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), live)
    assert (adv[0, :2] > 0).all() and (adv[1, :2] < 0).all()
    assert not adv[:, 2].any()


def test_correlated_log_probability_uses_candidate_previous_mean():
    from mini_workbench.transfer.adapt import NOISE, log_probability

    mean = torch.zeros(2, 3, 4)
    action = NOISE.expand_as(mean).clone()
    before = log_probability(mean, action, 0.7)
    mean[:, 0] = NOISE
    after = log_probability(mean, action, 0.7)
    assert (after[:, 0] > before[:, 0]).all()
    assert (after[:, 1] < before[:, 1]).all()
    torch.testing.assert_close(after[:, 2], before[:, 2])


def test_partial_labels_never_reveal_an_excluded_pair():
    from mini_workbench.transfer.commands import DESTINATIONS, ITEM, ITEMS, TARGET
    from mini_workbench.transfer.parse import examples

    prompts, labels = examples()
    for goal in OMISSIONS:
        a, b = ITEM[goal], TARGET[goal]
        for prompt, (_, item, target) in zip(
            prompts[PROMPTS.size :], labels[PROMPTS.size :], strict=True
        ):
            assert (item < 0) != (target < 0)
            assert not (ITEMS[a] in prompt.split() and DESTINATIONS[b] in prompt.split())


def test_new_verbs_are_disjoint_from_training():
    from mini_workbench.transfer.parse import examples
    from mini_workbench.transfer.verbs import texts

    old, _ = examples()
    assert set(texts().flat).isdisjoint(old)


def test_discrete_reader_preserves_predicted_fields_without_goal_labels():
    from mini_workbench.transfer.retention import discrete

    scores = torch.tensor([[[0.0, 0.1, 0.9, 0.3, 0.7, 0.8, 0.2, 0.0, 0.0]]])
    assert discrete(scores).tolist() == [[[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]]


def test_typo_does_not_silently_run_clean_evaluation():
    from mini_workbench.transfer.audit import evaluate

    cfg = Recipe()
    with pytest.raises(ValueError, match="Unknown intervention"):
        evaluate(Actor(cfg, bank(cfg).shape[-1]), 14, 16, stress="slipp")


@pytest.mark.parametrize("fusion", ["roles", "late"])
def test_neutral_maps_need_only_rgb_and_support_both_training_losses(fusion):
    from mini_workbench.transfer.learn import collect

    torch.manual_seed(51)
    recipe = Recipe(
        view="pixels",
        fusion=fusion,
        width_grip=True,
        auxiliary=True,
        segment=True,
        omit=OMISSIONS[0],
        disturb=True,
    )
    codes = bank(recipe)
    model = Actor(recipe, codes.shape[-1])
    data = collect(model, codes, 93, 8, 0.5, True)
    assert not (data.ids == recipe.omit).any()
    height = data.proprio[:, :, 2]
    maps, _ = model.cnn(data.obs, height)
    shifted, _ = model.cnn(data.obs, height + 1)
    torch.testing.assert_close(maps, shifted)
    action, _, (geometry, logits) = model(data.obs, data.proprio, data.text, None)
    error = (geometry - data.geometry).square().mean()
    loss = model.cnn.segmentation(logits, data.masks).mean() + error + action.square().mean()
    loss.backward()
    assert model.cnn.conv[0].weight.grad.abs().sum() > 0
    assert model.predict.weight.grad.abs().sum() > 0


def test_wrong_noun_changes_actor_input_without_redefining_the_requested_item():
    from mini_workbench.transfer.audit import evaluate
    from mini_workbench.transfer.commands import ITEM, TARGET

    cfg = Recipe(view="pixels", fusion="late", width_grip=True)
    codes = bank(cfg).clone()
    codes[..., 3:5] = codes[..., 3:5].flip(-1)
    actor = Actor(cfg, codes.shape[-1])
    task = OMISSIONS[0]
    trace = []
    env = evaluate(actor, 76, 4, codes=codes, only=task, stress="dark", trace=trace)
    assert (env.item == ITEM[task]).all()
    assert (env.side == TARGET[task]).all()
    assert codes[task, 0, 3 + ITEM[task]] == 0
    assert all(not frame[-1].any() for frame in trace)
