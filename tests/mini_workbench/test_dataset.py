"""Structural, leakage, contrast and motor-boundary checks without model downloads."""

import pytest
import torch
from torch.nn import functional as F

from mini_workbench.dataset import data, diversity, models, motor, offline, score
from mini_workbench.followup import bank
from mini_workbench.followup.policy import GRID, Policy
from mini_workbench.transfer.commands import OMISSIONS


def row(text, task=0, split="train", twin="", flags=""):
    return data.Row(
        "a01", task, text, flags, twin, split, bool(data.RESERVE.search(data.normalize(text)))
    )


def test_prune_protects_test_patterns_and_drops_orphan_pair_link():
    rows = [
        row("We’ll keep this yellow thing airborne!!", 0, "test"),
        row("WE'LL KEEP THIS YELLOW THING AIRBORNE."),
        row("We'll keep this blue thing airborne.", 1, twin="a01-A1"),
        row("Let's hold the lighter object up!", 0, twin="a01-A1"),
        row("Raise the cuboid above my papers.", 1),
        row("Move my scrubber, please.", split="dev"),
        row(bank.prompts()[0, 0]),
    ]
    kept, removed = data.prune(rows)
    assert [r.text for r in kept] == [rows[0].text, rows[3].text]
    assert not kept[1].twin
    assert removed["a01", "alias"] == 2
    assert removed["a01", "pattern"] == 1
    assert removed["a01", "legacy"] == 1


def test_normalization_catches_case_unicode_and_punctuation():
    assert data.normalize("ＤＯＮ’T! grab, the─blue...") == data.normalize("don't grab the blue")
    assert data.normalize("L then R") != data.normalize("R then L")
    assert diversity.compare(
        ["tap this then grab that"], ["Tap this then grab that!", "unrelated words here"]
    ) == [1.0, 0]


def test_semantics_cover_order_clarification_and_compound_requests():
    assert len(set(zip(data.FAMILY, data.ITEM, strict=True))) == len(data.TASKS)
    assert [(data.ITEM[i], data.FAMILY[i]) for i in range(2, 6)] == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert data.ITEM[16] != data.ITEM[17] and data.FAMILY[16] == data.FAMILY[17]
    for task, required in [
        (8, ("first_touch", "sustain", "ordered")),
        (10, ("open_drawer", "grasp", "sustain")),
        (14, ("clarify",)),
        (17, ("ordered", "keep_open")),
    ]:
        labels = row("x", task, flags="nc").labels()
        attr = dict(zip([*data.ACTIONS, *data.FLAGS], labels, strict=True))
        assert attr["n"] == attr["c"] == 1 and not attr["i"]
        assert all(attr[key] for key in required)


def test_committed_corpus_is_disjoint_and_all_folds_keep_their_counts():
    rows = data.dataset()
    data.audit(rows)
    assert {r.author for r in rows} == {f"a{i:02d}" for i in range(1, 33)}
    assert not set(map(data.normalize, bank.prompts().flat)) & {
        data.normalize(r.text) for r in rows
    }
    for omit in OMISSIONS:
        for label in ("all", "1", "4", "16", "budget", "mix", "light", "strong"):
            ix = models.choose(rows, 201, omit, label)
            assert all(rows[i].split == "train" and rows[i].task != omit for i in ix)
            if label == "budget":
                assert len(ix) == 3120
            if label.isdecimal():
                assert len({rows[i].author for i in ix}) == int(label)
        samples = motor.samples(rows, omit, 201)
        assert (samples[omit] == -1).all()
        assert {i for i in samples.flat if i >= 0} == {
            i for i, r in enumerate(rows) if r.task < 10 and r.task != omit and r.split == "train"
        }


def test_hard_negative_pairs_never_include_a_removed_utterance():
    rows = [
        row("one", 0, twin="x"),
        row("two", 1, twin="x"),
        row("three", 2, twin="y"),
        row("four", 3, twin="y"),
    ]
    keep = models.choose(rows, 201, 2, "all")
    assert models.twins([rows[i] for i in keep]).tolist() == [[0, 1]]
    assert models.twins(rows[:1]).shape == (0, 2)


def test_partial_label_objective_never_teaches_the_missing_side_implies_an_item():
    # With sponge-left held out, brick-left teaches left but no noun.
    fam = torch.zeros(1, 9, requires_grad=True)
    item = torch.zeros(1, 2, requires_grad=True)
    scores = fam[:, models.FAMILIES] + item[:, models.ITEMS]
    models.matched_loss(scores, torch.tensor([4]), 2).backward()
    torch.testing.assert_close(item.grad, torch.zeros_like(item))
    assert fam.grad[0, 1] < 0
    # For sponge-right, the direction is confounded but the noun is supported.
    fam.grad = None
    item.grad = None
    scores = fam[:, models.FAMILIES] + item[:, models.ITEMS]
    models.matched_loss(scores, torch.tensor([3]), 2).backward()
    torch.testing.assert_close(fam.grad[0, 1], fam.grad[0, 2])
    assert item.grad[0, 0] < 0


@pytest.mark.parametrize("cfg", [models.ATTN, models.POSITION])
def test_token_pooling_ignores_padding_and_does_not_mix_sentences(cfg):
    torch.manual_seed(1)
    reader = models.Reader(31, cfg).eval()
    x = torch.randn(2, 31)
    tokens = F.normalize(torch.randn(2, 6, 384), dim=-1)
    expected = reader(x, tokens)
    padded = F.pad(tokens, (0, 0, 0, 11))
    torch.testing.assert_close(expected, reader(x, padded))
    torch.testing.assert_close(expected[:1], reader(x[:1], tokens[:1]))
    torch.testing.assert_close(expected.norm(dim=1), torch.ones(2))
    assert reader.logits(expected).shape == (2, len(data.TASKS))


@pytest.mark.parametrize("name", list(models.GRID))
def test_training_objectives_have_finite_gradients_on_minimal_pairs(name):
    cfg = models.GRID[name]
    reader = models.Reader(32, cfg)
    y = torch.tensor([0, 1, 1, 0, 3, 4, 4, 3])
    x = torch.randn(len(y), 32)
    z = reader(x, torch.randn(len(y), 4, 384))
    teacher = F.normalize(torch.randn_like(z))
    attrs = torch.tensor([row("x", int(task)).labels() for task in y], dtype=torch.float)
    loss = models.objective(reader, z, x, y, attrs, teacher, 2)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(reader.linear.weight.grad).all()


def test_pair_coverage_requires_both_and_includes_cross_slice_twin():
    logits = torch.tensor([[7.0, 0.0], [7.0, 0.0]])
    y = torch.tensor([0, 1])
    perfect = torch.eye(2)
    result = offline.measure(perfect, logits, perfect, y, torch.tensor([[0, 1]]), 1, [0])
    assert result["correct"] == result["pairs"] == result["rank"] == 1
    assert result["both"] == 0


def test_dense_boundary_exactly_replays_the_same_skip_actor():
    policy = Policy(GRID["skip"], 201).eval()
    dense = motor.actor(201, 8).eval()
    images = torch.randint(256, (2, 3, 64, 12), dtype=torch.uint8)
    p = torch.randn(2, 3, 8)
    text = torch.randn(2, 384)
    with torch.no_grad():
        z = policy.encoder(text)
        before = policy(images, p, text, None)
        after = dense(images, p, z, None)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b)


def test_speaker_padding_cannot_enter_denominators_or_change_input(monkeypatch):
    rows = [row(str(i), i % 10, "test") for i in range(680)]
    seen = []

    def inspect(rollout, policy, codes):
        seen.append(codes[rollout.actor_ids, rollout.forms])

    monkeypatch.setattr(score.Rollout, "run", inspect)
    z = torch.randn(len(rows), models.DIM)
    b, ids = score.speaker_rollout(offline.Job("legacy", 201, 2), None, 19121, z, rows)
    keep = ids >= 0
    assert sorted(ids[keep]) == list(range(len(rows)))
    assert all(
        rows[i].task == task for i, task in zip(ids[keep], b.env.requests[keep], strict=True)
    )
    torch.testing.assert_close(seen[0][keep], z[ids[keep]])


def test_pairs_with_a_trivial_extra_word_cannot_cross_splits():
    single = "Turn back and give the porous pad a soft tap"
    train = row(single, 6)
    test = row(single + " please", 6, "test")
    cleaned, exclusions = data.prune([train, test])
    assert cleaned == [test]
    assert exclusions[train.author, "near"] == 1


def test_writing_control_preserves_color_rows_and_excludes_development_examples():
    from mini_workbench.dataset.replacement import swap

    width = bank.SIZES[-1]
    old = torch.zeros((14, width, 1))
    rows = [row("command", task) for task in bank.MOTOR_TASKS for _ in range(width)]
    rows.extend(row("dev", task, "dev") for task in bank.MOTOR_TASKS)
    features = torch.tensor(
        [[r.task + 1 if r.split == "train" else -1] for r in rows], dtype=torch.float
    )
    changed = swap(old, rows, features, 201, 2)
    assert not old.any()
    for task in range(14):
        expected = task + 1 if task < 10 and task != 2 else 0
        assert changed[task].eq(expected).all()


@pytest.mark.parametrize("omit", OMISSIONS)
def test_placement_bias_partitions_one_identical_command_per_relation(omit):
    from mini_workbench.dataset.bias import partition

    y = torch.tensor(OMISSIONS)
    masks = partition(y, omit)
    assert all(int(mask.sum()) == 1 for mask in masks.values())
    assert torch.stack(list(masks.values())).sum(0).eq(1).all()
    assert y[masks["omitted"]].item() == omit
    assert data.ITEM[y[masks["same_side"]].item()] != data.ITEM[omit]


def test_partial_supervision_retains_some_unpaired_noun_gradient():
    from mini_workbench.dataset.bias import EXTRA

    reader = models.Reader(32, EXTRA["base_partial"])
    z = torch.randn(1, models.DIM)
    logits = reader.logits(z)
    y = torch.tensor([4])
    full = F.cross_entropy(logits, y)
    matched = models.matched_loss(logits, y, 2)
    partial = models.objective(reader, z, None, y, None, None, 2)
    assert matched < partial < full


def test_adapter_centers_without_shrinking_constant_targets():
    from mini_workbench.dataset.align import ridge

    x = torch.randn(12, models.DIM)
    y = torch.randn(1, models.DIM).expand_as(x)
    w, b = ridge(x, y)
    torch.testing.assert_close(x @ w + b, y)
    torch.testing.assert_close(w, torch.zeros_like(w))
