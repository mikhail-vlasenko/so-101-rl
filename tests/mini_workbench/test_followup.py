"""Protocol checks for the local dense-goal study. No weights or downloads needed."""

import numpy as np
import pytest
import torch

from mini_workbench.followup import bank, probe
from mini_workbench.followup.evaluate import Case, Gate, Rollout, Snapshot, phases
from mini_workbench.followup.policy import GRID, Policy
from mini_workbench.followup.score import calibration
from mini_workbench.followup.task import Trial
from mini_workbench.followup.train import collect, slots
from mini_workbench.transfer.commands import HOLD, ITEM, OMISSIONS, TARGET, TOUCH
from mini_workbench.transfer.desk import HORIZON, layouts
from mini_workbench.transfer.teacher import correction


def test_nested_text_bank_leaves_out_whole_sentence_frames_and_aliases():
    rows = bank.prompts()
    split = bank.SIZES[-1]
    train = set(rows[:, :split].flat)
    test = set(rows[:, split:].flat)
    assert len(train) - split >= 3000 and len(test) >= 500
    assert not train & test
    assert "Can you get the sponge off the table for me?" in test
    for word in ("scrubber", "cuboid", "ruby", "cobalt", "receptacle"):
        assert any(word in s for s in test)
        assert all(word not in s for s in train)
    assert all("you don't" not in s and "to don't" not in s for s in train)


def test_probe_and_motor_sampling_never_read_omitted_or_held_out_vectors():
    first = bank.SIZES[0]
    x = torch.randn(len(bank.NAMES), first + 1, 384)
    x[2] = torch.nan
    x[:, first:] = torch.nan
    reader = probe.train("linear", 11, 2, first, x)
    assert all(torch.isfinite(p).all() for p in reader.state_dict().values())
    actor = Policy(GRID["small"], 11)
    batch = collect(actor, x, 2, 13, 128, 1)
    assert torch.isfinite(batch.text).all()
    assert not batch.complete[:, 0].any()
    assert batch.complete[:, -1].any()


def test_chained_teacher_reaches_both_steps_within_deadline():
    ids = np.repeat(bank.MOTOR_TASKS, 32)
    env = Trial(layouts(len(ids), np.random.default_rng(121)), ids)
    for _ in range(HORIZON):
        env.step(correction(env), np.zeros(len(ids)), 0)
    assert env.win.all(), np.bincount(ids[~env.win])
    assert not env.pending.any()
    assert torch.equal(slots()[8:], slots()[:2])


def test_touch_advances_prefix_without_completing_or_carrying_over_streak():
    env = Trial(layouts(1, np.random.default_rng(101)), np.array([8]))
    assert env.verb[0] == TOUCH and env.item[0] == 1
    env.hand[0, :2] = env.subject[0]
    env.hand[0, 2] = 3
    for _ in range(2):
        env.step(np.zeros((1, 4)), np.zeros(1), 0)
    assert env.verb[0] == HOLD and env.item[0] == 0
    assert not env.win[0] and not env.complete[0] and env.streak[0] == 0
    assert not env.failed[0]


def test_touch_failure_cannot_be_erased_by_reopening_and_retrying():
    env = Trial(layouts(1, np.random.default_rng(87)), np.array([6]))
    env.hand[0, :2] = env.subject[0]
    env.hand[0, 2] = 35
    env.jaw[:] = env.stall[:, 0] + 0.05
    env.step(np.array([[0, 0, 0, -1]]), np.zeros(1), 0)
    assert env.failed[0]
    for _ in range(10):
        env.step(correction(env), np.zeros(1), 0)
    assert env.streak[0] >= 2
    assert not env.complete[0] and not env.win[0]


def test_sustained_hold_is_revocable_and_placement_still_requires_release():
    env = Trial(layouts(3, np.random.default_rng(838)), np.array([0, 0, 2]))
    env.hand[:] = [0, 0, 95]
    env.hand[1, 0] = 70
    env.held[:] = 0
    env.jaw[:] = env.stall[:, 0]
    for _ in range(14):
        env.step(np.zeros((3, 4)), np.zeros(3), 0)
    assert not env.complete.any()
    env.step(np.zeros((3, 4)), np.zeros(3), 0)
    assert env.complete.tolist() == [True, False, False]
    assert phases(env)["loaded_place"].tolist() == [False, False, True]
    env.step(np.tile([0, 0, 0, 1], (3, 1)), np.zeros(3), 0)
    assert not env.complete.any() and env.lost[0]
    assert env.first.tolist() == [15, 0, 0]
    assert phases(env)["hold_dropped"][0]


@pytest.mark.parametrize("omit", OMISSIONS)
def test_instruction_interventions_cannot_change_scored_noun_or_side(omit):
    cases = [Case(omit, t) for t in ("clean", "wrong_item", "wrong_side")]
    b = Rollout(606, cases, omit, n=1)
    assert (b.env.item == ITEM[omit]).all() and (b.env.side == TARGET[omit]).all()
    assert ITEM[b.actor_ids].tolist() == [ITEM[omit], 1 - ITEM[omit], ITEM[omit]]
    assert TARGET[b.actor_ids].tolist() == [TARGET[omit], TARGET[omit], 1 - TARGET[omit]]
    assert np.unique(b.forms).size == 1
    assert (b.env.obj[0] == b.env.obj).all()
    other = Trial(b.env.layout, b.actor_ids)
    for _ in range(HORIZON):
        act = correction(other)
        other.step(act, np.zeros(3), 0)
        b.env.step(act, np.zeros(3), 0)
    assert other.win.all()
    assert b.env.win.tolist() == [True, False, False]
    assert b.env.wrong[1] and b.env.opposite[2]


def test_gate_resets_and_scores_at_decision_even_if_goal_later_becomes_true():
    g = Gate(2)
    for t in range(5):
        g.update(t, np.array([0.98, 0.89 if t == 1 else 0.99]), np.array([t >= 3, t >= 4]))
    assert g.tick.tolist() == [2, 4]
    assert g.valid.tolist() == [False, True]


def test_p_done_cannot_end_rollout_or_change_actions():
    policy = Policy(GRID["linear"], 12)
    text = torch.randn(len(bank.NAMES), bank.prompts().shape[1], 384)
    results = []
    for bias in (-100.0, 100.0):
        with torch.no_grad():
            policy.completion[-1].bias.fill_(bias)
        results.append(Rollout(606, [Case(2)], 2, n=4).run(policy, text))
    a, b = results
    assert a.env.tick == b.env.tick > HORIZON
    assert (a.gate.tick == -1).all() and (b.gate.tick == 2).all()
    np.testing.assert_array_equal(a.env.hand, b.env.hand)
    np.testing.assert_array_equal(a.env.first, b.env.first)
    bins = list(calibration(b))
    assert bins[-1]["n"] == 4 * (HORIZON + 1)
    assert bins[-1]["positive"] == b.truth.sum()


def test_handoff_preserves_load_offset_and_controller_feedback():
    table = layouts(1, np.random.default_rng(600))
    env = Trial(table, np.array([0]))
    env.hand[:] = [10, 0, 98]
    env.held[:] = 0
    env.offset[:] = [4, -3]
    env.jaw[:] = env.stall[:, 0]
    prev = np.array([[0, 0, 0, -1]], "f")
    for _ in range(15):
        env.step(prev, np.zeros(1), 0)
    snap = Snapshot(1)
    snap.save(env, prev, env.complete)
    new = Trial(table, np.array([2]))
    act = np.zeros_like(prev)
    snap.restore(new, act, slice(None))
    np.testing.assert_array_equal(act, prev)
    assert new.first[0] == 0 and new.streak[0] == 0
    new.step(act, np.zeros(1), 0)
    np.testing.assert_array_equal(new.subject, env.subject)
    assert new.held[0] == 0 and new.lift[0]


@pytest.mark.parametrize("name", ["linear", "film", "cross", "late", "both", "mlp_tune", "slots"])
def test_causal_stream_matches_training_and_has_expected_goal_gradients(name):
    policy = Policy(GRID[name], 41)
    obs = torch.randint(256, (2, 5, 64, 12), dtype=torch.uint8)
    motor = torch.randn(2, 5, 8)
    text = slots()[:2] if name == "slots" else torch.randn(2, 384)
    full = policy(obs, motor, text, None)
    hidden = None
    for i in range(5):
        step = policy(obs[:, i : i + 1], motor[:, i : i + 1], text, hidden)
        torch.testing.assert_close(step.action[:, 0], full.action[:, i])
        torch.testing.assert_close(step.done[:, 0], full.done[:, i])
        hidden = step.hidden
    if full.weights is not None:
        torch.testing.assert_close(full.weights.sum(-1), torch.ones((2, 5, 4)))
    if name != "slots":
        (full.action.sum() + full.done.sum()).backward()
        assert all((p.grad is not None) == policy.cfg.tune for p in policy.encoder.parameters())


def test_loaded_rehearsal_keeps_physical_state_without_crediting_a_delivery():
    from mini_workbench.followup.train import rehearse_handoff

    ids = np.tile(bank.MOTOR_TASKS, 32)
    env = Trial(layouts(len(ids), np.random.default_rng(46)), ids)
    prev = np.zeros((len(ids), 4), "f")
    xy = env.subject.copy()
    rehearse_handoff(env, prev, 22)
    loaded = env.held >= 0
    assert loaded.any() and env.place[loaded].all() and (~loaded & env.place).any()
    np.testing.assert_allclose(env.hand[loaded, :2] + env.offset[loaded], xy[loaded], atol=1e-5)
    assert (env.height[loaded, env.item[loaded]] == env.hand[loaded, 2]).all()
    assert (env.jaw[loaded] == env.stall[loaded, env.item[loaded]]).all()
    assert not (env.over | env.win | env.placed | env.lift).any()


def test_memory_handoff_captures_only_first_decision_with_previous_hidden_state():
    b = Rollout(606, [Case(0)], 2, n=2)
    for t in range(6):
        b.env.tick = t
        b.record(np.array([0.99, 0.99 if t >= 2 else 0.01]), torch.full((2, 64), float(t - 1)))
    assert b.gate.tick.tolist() == [2, 4]
    assert b.snapshots["gate"].history[:, 0].tolist() == [1.0, 3.0]


def test_second_prompt_copies_brick_hold_subgroup_into_a_fresh_batch():
    source = Rollout(606, [Case(0), Case(1)], 4, n=3)
    target = Rollout(606, [Case(4)], 4, n=3)
    rows = source.group(1)
    source.env.hand[rows, 2] = 92
    source.env.held[rows] = 1
    source.prev[rows, 3] = -1
    snap = source.snapshots["gate"]
    snap.save(source.env, source.prev, rows)
    snap.restore(target.env, target.prev, rows)
    assert (target.env.held == 1).all()
    assert (target.env.hand[:, 2] == 92).all()
    assert (target.prev[:, 3] == -1).all()


def test_extra_grammar_keeps_fresh_frames_and_novel_aliases_out_of_training():
    from mini_workbench.followup.variety import sentences

    extra = sentences()
    train, fresh = extra[:, :192], extra[:, 192:]
    assert fresh.size >= 500
    assert not set(bank.prompts().flat) & set(extra.flat)
    assert all("scrubber" not in s and "cuboid" not in s for s in train.flat)
    assert all("scrubber" in s or "cuboid" in s for s in fresh[:, 3::4].flat)
