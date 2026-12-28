"""Physical counterexamples, held-out binding and supervision on the everyday desk."""

from itertools import product

import numpy as np
import pytest
import torch

from mini_workbench.everyday import fit, score, task, text
from mini_workbench.followup import train
from mini_workbench.followup.evaluate import Case
from mini_workbench.followup.task import Trial
from mini_workbench.transfer.camera import render
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.desk import HORIZON, SETTLE, layouts
from mini_workbench.transfer.sensors import motor
from mini_workbench.transfer.teacher import correction


def make(names, seed=721):
    ids = np.array([task.NAMES.index(n) for n in names])
    return task.Everyday(layouts(len(ids), np.random.default_rng(seed)), ids)


def step(env, action=None):
    if action is None:
        action = np.zeros((env.n, 4), dtype="f")
    env.step(action, np.zeros(env.n), 0)


def test_all_new_tasks_are_reachable_with_time_to_spare():
    n = 48
    scene = layouts(n, np.random.default_rng(819))
    ids = np.repeat(task.TASKS, n)
    env = task.Everyday(scene.take(np.tile(np.arange(n), len(task.TASKS))), ids)
    for _ in range(HORIZON):
        step(env, task.guide(env))
    assert env.complete.all() and not env.failed.any()
    assert np.all((env.first > 0) & (env.first < HORIZON))
    np.testing.assert_array_equal(env.held >= 0, np.isin(task.VERB[ids], ("hold", "grip", "carry")))
    assert not env.pending.any() and not env.requires_prefix.any()


def test_original_commands_preserve_old_teacher_judge_and_rollouts():
    rng = np.random.default_rng(88)
    ids = np.tile(task.CORE, 24)
    scene = layouts(len(ids), rng)
    new = task.Everyday(scene, ids)
    old = Trial(scene, ids)
    for t in range(HORIZON):
        action = correction(old)
        np.testing.assert_array_equal(action, task.guide(new))
        action[::2] = rng.uniform(-1, 1, (len(ids) // 2, 4))
        stimulus = rng.choice([-3, 0, 1, 4], len(ids)) if t == 8 else np.zeros(len(ids))
        for env in (new, old):
            env.step(action, stimulus, 27)
        for a, b in (
            (new.complete, old.complete),
            (new.failed, old.failed),
            (new.first, old.first),
            (new.obj, old.obj),
            (new.held, old.held),
        ):
            np.testing.assert_array_equal(a, b)


def test_virtual_destinations_are_invisible_with_matched_physics():
    ids = np.asarray(task.TASKS)
    env = task.Everyday(layouts(1, np.random.default_rng(54)).take(np.zeros(len(ids), int)), ids)
    assert len(np.unique(env.goal, axis=0)) > 2
    rgb = render(env, True, False)[0]
    feedback = motor(env, np.zeros((env.n, 4)))
    for values in (rgb, feedback):
        np.testing.assert_array_equal(values, np.repeat(values[:1], len(ids), 0))


def test_pickup_or_original_position_alone_cannot_count_as_return():
    env = make(["return_sponge", "front_sponge"])
    assert env.inside().tolist() == [True, False]
    for _ in range(SETTLE + 1):
        step(env)
    assert not env.complete.any()
    for _ in range(HORIZON):
        step(env, task.guide(env))
    assert env.complete.all()
    assert env.released.all() and env.lift.all()
    assert np.linalg.norm(env.subject[0] - env.start_xy[0]) <= 16
    np.testing.assert_allclose(env.subject[1], task.FRONT, atol=1e-3)


def test_moving_reference_disqualifies_an_otherwise_valid_relative_placement():
    env = make(["beside_sponge_left", "beside_brick_right"])
    env.obj[env.row, 1 - env.item, 0] += task.QUIET + 1
    for _ in range(HORIZON):
        step(env, task.guide(env))
    assert env.inside().all()
    assert env.failed.all() and not env.win.any()


def test_hover_cannot_be_earned_after_tapping_or_by_passing_over():
    env = make(["hover_sponge", "hover_sponge"])
    env.hand[:, :2] = env.subject
    env.hand[:, 2] = [3, 50]
    step(env)
    env.hand[:, 2] = 50
    for _ in range(SETTLE - 2):
        step(env)
    assert not env.win.any()
    step(env)
    assert env.complete.tolist() == [False, True]
    env.hand[:, 2] = 3
    step(env)
    assert env.failed.all() and not env.complete.any()


def test_gripping_in_place_and_lifting_are_distinct():
    env = make(["grip_sponge", "grip_sponge", "hold_sponge"])
    env.hand[:, :2] = env.subject
    env.hand[:, 2] = [2, 20, 2]
    env.held[:] = env.item
    env.jaw[:] = env.stall[env.row, env.item]
    step(env)
    env.hand[:, 2] = 2
    for _ in range(SETTLE):
        step(env)
    assert env.failed.tolist() == [False, True, False]
    assert env.complete.tolist() == [True, False, False]


def test_carry_requires_containment_and_fails_on_release():
    env = make(["carry_brick_right", "carry_brick_right", "place_brick_right"])
    env.hand[:, :2] = env.goal
    env.hand[1, 0] += 35
    env.hand[:, 2] = 90
    env.held[:] = env.item
    env.jaw[:] = env.stall[env.row, env.item]
    for _ in range(SETTLE):
        step(env)
    assert env.complete.tolist() == [True, False, False]
    step(env, np.tile([0, 0, 0, 1], (3, 1)))
    assert env.failed.tolist() == [True, True, False]
    assert not env.complete.any()


@pytest.mark.parametrize("omit", OMISSIONS)
def test_linked_and_rotated_exclusions_keep_same_number_of_actions(omit):
    linked = set(task.supported(True, omit))
    rotated = set(task.supported(True, omit, True))
    assert len(linked) == len(rotated) == 21
    assert omit not in linked | rotated
    assert len(task.supported(False, omit)) == 7
    for verb in task.DIRECTIONAL:
        withheld = task.INTENTS.index((verb, task.ITEM[omit], task.SIDE[omit]))
        assert withheld not in linked
        assert (withheld in rotated) == (verb != "place")
        assert sum(task.VERB[i] == verb for i in rotated) == 3


def test_direction_difference_is_consistent_in_dense_training_targets():
    z = fit.anchors(202)
    diffs = []
    for v, i in product(task.DIRECTIONAL, (0, 1)):
        left, right = [task.INTENTS.index((v, i, s)) for s in (0, 1)]
        diffs.append(z[right] - z[left])
    for d in diffs[1:]:
        torch.testing.assert_close(d, diffs[0])
    torch.testing.assert_close(z.norm(dim=1), torch.ones(len(z)))


@pytest.mark.parametrize("anchored", [True, False])
def test_fitting_cannot_read_held_or_evaluation_vectors(anchored):
    job = fit.Job(201, 2, "wide", "small", anchored)
    x = torch.randn(len(task.TASKS) * text.TOTAL, 20)
    original = fit.language(job, x)
    shaped = x.reshape(len(task.TASKS), text.TOTAL, -1)
    shaped[task.withheld(job.omit)] = torch.nan
    shaped[:, text.TRAIN :] = torch.nan
    changed = fit.language(job, x)
    for a, b in zip(original.parameters(), changed.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_randomized_mixed_training_cannot_sample_excluded_goal_codes():
    ids = task.supported(True, 3)
    codes = torch.full((len(task.TASKS), text.TRAIN, fit.DIM), torch.nan)
    codes[list(ids)] = torch.rand(len(ids), text.TRAIN, fit.DIM)
    demo = train.collect(
        fit.actor(201, text.TRAIN),
        codes,
        3,
        123,
        128,
        1.0,
        train.Suite(ids, task.Everyday, task.guide),
    )
    assert torch.isfinite(demo.text).all()
    assert torch.isfinite(demo.action).all()


def test_ordinary_frames_and_paired_starts_are_identical_across_goals():
    table = text.phrases()
    assert table.shape == (len(task.TASKS), text.TOTAL)
    b = score.started(771, [Case(i) for i in task.TASKS], 3, text.TRAIN, text.PLAIN)
    for i in task.TASKS:
        np.testing.assert_array_equal(b.forms[b.group(0)], b.forms[b.group(i)])
        np.testing.assert_array_equal(b.env.obj[b.group(0)], b.env.obj[b.group(i)])
    assert set(b.forms) == set(range(text.TRAIN, text.TRAIN + text.PLAIN))
    assert len(text.speakers(table)) > 100


@pytest.mark.parametrize("rotate", [True, False])
def test_analogy_reconstructs_ideal_goals_without_reading_withheld_values(rotate):
    from mini_workbench.everyday import analogy

    expected = fit.anchors(203)
    for omit in OMISSIONS:
        masked = expected.clone()
        held = task.withheld(omit, rotate)
        masked[held] = torch.nan
        for i in np.flatnonzero(held):
            torch.testing.assert_close(analogy.compose(masked, i), expected[i])


def test_no_side_projection_of_neutral_actions():
    z = fit.anchors(202)
    direction = z[3] - z[2]
    torch.testing.assert_close(
        z[task.SIDE < 0] @ direction, torch.zeros(int((task.SIDE < 0).sum()))
    )


def test_early_satisfaction_and_deadline_success_are_distinct_in_pairs():
    b = score.started(319, [Case(i) for i in task.CORE], 2, text.TRAIN, text.PLAIN)
    b.truth[b.group(2), 20] = True
    b.truth[b.group(3), -1] = True
    pairs = list(score.pairs(b, {}, task.CORE))
    assert pairs[0]["both"] == b.n and pairs[0]["end"] == 0


def test_extra_practice_keeps_exactly_the_same_training_requests_and_reader():
    for j in fit.jobs():
        if j.scope == "extended":
            standard = j._replace(scope="wide")
            assert standard in fit.jobs()
            assert j.training == standard.training
            assert j.rounds * len(task.supported(False, j.omit)) == standard.rounds * len(
                j.training
            )


def test_grip_tracking_excludes_lifts_after_first_success():
    from mini_workbench.everyday.progress import Tracked

    env = Tracked(
        layouts(2, np.random.default_rng(34)), np.full(2, task.NAMES.index("grip_sponge"))
    )
    env.hand[:, :2] = env.subject
    env.hand[:, 2] = 2
    env.held[:] = env.item
    env.jaw[:] = env.stall[env.row, env.item]
    step(env)
    env.hand[0, 2] = 20
    for _ in range(SETTLE):
        step(env)
    env.hand[:, 2] = 20
    step(env)
    assert env.failed.all()
    assert env.raised.tolist() == [True, False]
    assert env.win.tolist() == [False, True]


def test_diagnostic_cannot_extend_a_core_job_to_tasks_outside_its_scope():
    job = fit.Job(201, 4, "core", "small", True)
    assert job.omissions == [4]
    for j in fit.jobs():
        assert set(j.omissions).isdisjoint(j.training)
        assert set(j.omissions) | set(j.training) == set(j.tasks)


def test_reflection_flips_both_patch_order_and_subpixels():
    from mini_workbench.everyday.execution import reflection
    from mini_workbench.transfer.pixels import patches

    image = np.arange(32 * 32 * 3).reshape(1, 32, 32, 3)
    sampled = image[:, 1::2, 1::2].copy()
    flipped = image.copy()
    flipped[:, 1::2, 1::2] = sampled[:, :, ::-1]
    raw = torch.from_numpy(patches(image))[:, None]
    expected = torch.from_numpy(patches(flipped))[:, None]
    torch.testing.assert_close(reflection(raw), expected)
    torch.testing.assert_close(reflection(reflection(raw)), raw)


def test_mirrored_commands_reverse_only_lateral_actions_and_geometry():
    from mini_workbench.everyday.execution import Frame, reflection

    policy = Frame(201)
    # Construct opposite frame decisions with identical internal goals.
    policy.axis[0] = 1
    with torch.no_grad():
        policy.compact[0].weight[:, 0] = 0
    text = torch.zeros(2, fit.DIM)
    text[:, 0] = torch.tensor([1, -1])
    obs = torch.randint(0, 256, (1, 3, 64, 12))
    feedback = torch.rand(1, 3, 8)
    mirror = feedback.clone()
    mirror[:, :, 0::4] *= -1
    out = policy(torch.cat((obs, reflection(obs))), torch.cat((feedback, mirror)), text, None)
    torch.testing.assert_close(out.action[0], out.action[1] * torch.tensor([-1, 1, 1, 1]))
    torch.testing.assert_close(out.geometry[0], out.geometry[1] * torch.tensor([-1, 1, -1, 1, 1]))
    torch.testing.assert_close(out.done[0], out.done[1])
    torch.testing.assert_close(
        out.masks[0].view(3, 8, 8, -1), out.masks[1].view(3, 8, 8, -1).flip(2)
    )


def test_calibration_never_reads_omitted_text_and_keeps_motion_query_specific():
    from mini_workbench.everyday.execution import Frame, Motion

    job = fit.Job(201, 3, "extended", "small", False)
    codes = torch.randn(len(task.TASKS), text.TRAIN, fit.DIM)
    codes[job.omissions] = torch.nan
    for cls in (Motion, Frame):
        actor = cls(201)
        actor.calibrate(codes, job.training)
        assert all(
            torch.isfinite(p).all() and not p.requires_grad for p in actor.compact.parameters()
        )
        assert torch.isfinite(actor.invariant(codes[list(job.training)])).all()
    actor = Motion(201)
    z = torch.randn(2, fit.DIM)
    raw = actor.query_goal(z, actor.goal(z))
    torch.testing.assert_close(raw, z * 3)
    assert not torch.allclose(actor.goal(z), raw)


def test_confirmation_uses_each_clean_scene_once_per_task():
    from mini_workbench.everyday.confirm import BANKS, scenes

    b = scenes(fit.Job(205, 5, "extended", "small", False), BANKS[0])
    assert [c.task for c in b.cases] == list(task.TASKS)
    np.testing.assert_array_equal(b.env.trays, b.env.layout.trays)
    np.testing.assert_array_equal(b.actor_ids, b.env.requests)
    assert np.all(b.tests == "clean")


def test_everyday_keeps_geometry_but_removes_visual_distractors():
    layout = layouts(64, np.random.default_rng(41))
    original = layout.light.copy()
    env = task.Everyday(layout, np.resize(task.TASKS, 64))
    assert env.layout.clutter.shape == (64, 0, 2)
    np.testing.assert_array_equal(env.layout.light, np.ones_like(original))
    np.testing.assert_array_equal(layout.light, original)
    np.testing.assert_array_equal(env.obj, layout.items)
    np.testing.assert_array_equal(env.trays, layout.trays)
    np.testing.assert_array_equal(env.layout.yaw, layout.yaw)
    assert np.ptp(env.obj[:, 0, 0]) > 0 and np.ptp(env.trays[:, 1, 0]) > 0


@pytest.mark.parametrize("beta", [0.0, 1.0])
@torch.no_grad()
def test_clean_collection_applies_teacher_and_policy_commands_without_noise(beta):
    class Observe(task.Everyday):
        def step(self, action, stimulus, magnitude):
            assert not np.any(stimulus)
            if self.tick == 0:
                np.testing.assert_array_equal(self.hand, self.layout.start)
                assert np.all(self.jaw == 1)
            super().step(action, stimulus, magnitude)
            assert not self.intervened.any()

    job = fit.Job(201, 2, "wide", "small", False)
    actor = fit.actor(job.seed, text.TRAIN)
    codes = torch.randn(len(task.TASKS), text.TRAIN, fit.DIM)
    data = train.collect(
        actor, codes, job.omit, 238, 64, beta, train.Suite(job.training, Observe, task.guide)
    )
    expected = (
        data.action
        if beta
        else actor(data.images, data.motors, data.text, None).action.clamp(-1, 1)
    )
    torch.testing.assert_close(data.motors[:, 1:, 4:], expected[:, :-1])


def test_movement_affinities_ignore_the_object_and_retain_direction():
    from mini_workbench.everyday.execution import affinity_keys

    ids = task.supported(True, 2)
    # Distinct training exemplars expose the intended similarity directly.
    bank = torch.eye(fit.DIM)[: len(ids)].repeat_interleave(text.TRAIN, dim=0)
    affinity = bank @ affinity_keys(bank, fit.LABELS[list(ids)][:, [0, 2]])

    def score_for(a, b):
        return affinity[ids.index(a) * text.TRAIN, ids.index(b) * text.TRAIN]

    right_sponge, right_brick, left_brick = 3, 5, 4
    assert score_for(right_sponge, right_brick) > 0.99
    assert 0.49 < score_for(right_sponge, left_brick) < 0.51
    assert score_for(right_sponge, 0) == 0


def test_calibrated_memory_preserves_query_information_for_the_combined_policy():
    from mini_workbench.everyday.execution import Combined

    actor = Combined(203)
    actor.memory = torch.nn.functional.normalize(torch.randn(8, fit.DIM), dim=-1)
    z = torch.randn(2, fit.DIM)
    internal = actor.goal(z)
    torch.testing.assert_close(actor.query_goal(z, internal), z * 3)
    assert not torch.allclose(internal, z * 3)
    torch.testing.assert_close(internal.norm(dim=-1), torch.full((2,), 3.0))


@pytest.mark.parametrize("hidden,maps", [(64, 8), (128, 4), (128, 8)])
def test_capacity_changes_recurrent_and_visual_width_without_extra_inputs(hidden, maps):
    from mini_workbench.followup.policy import Capacity
    from mini_workbench.transfer.pixels import patches

    policy = fit.actor(201, text.TRAIN, Capacity(hidden, maps))
    env = make(["place_brick_left", "hover_sponge", "grip_sponge"])
    rgb, mask = render(env, True, False)
    mask[mask == 5] = 3
    obs = torch.from_numpy(patches(rgb))[:, None].repeat(1, 3, 1, 1)
    labels = torch.from_numpy(patches(mask))[:, None].repeat(1, 3, 1, 1)
    feedback = torch.from_numpy(motor(env, np.zeros((env.n, 4))))[:, None].repeat(1, 3, 1)
    goal = torch.randn(env.n, fit.DIM)
    batch = policy(obs, feedback, goal, None)
    assert batch.hidden.shape == (env.n, hidden)
    assert batch.weights.shape == (env.n, 3, maps, maps)
    assert batch.masks.shape[-1] == 4
    assert batch.geometry.shape[-1] == 5
    history = None
    for t in range(3):
        step_output = policy(obs[:, t : t + 1], feedback[:, t : t + 1], goal, history)
        history = step_output.hidden
        torch.testing.assert_close(step_output.action[:, 0], batch.action[:, t])
        torch.testing.assert_close(step_output.done[:, 0], batch.done[:, t])
    loss = policy.cnn.segmentation(batch.masks, labels).mean() + batch.action.square().mean()
    loss.backward()
    assert policy.query.weight.grad.abs().sum() > 0
    assert policy.gru.weight_hh.grad.abs().sum() > 0


def test_capacity_grid_keeps_the_reader_and_omissions_fixed():
    from mini_workbench.everyday import capacity

    configs = {c for _, c in capacity.jobs()}
    assert configs == set(product((64, 128), (4, 8)))
    for job, c in capacity.jobs():
        assert job.scope == "extended" and not job.anchored and job.backbone == "small"
        assert set(job.training).isdisjoint(job.omissions)


def test_first_stop_objective_cannot_recover_credit_after_a_false_stop():
    from mini_workbench.everyday.completion import first_utility

    truth = torch.tensor([[0.0, 1.0, 1.0]])
    false_then_right = torch.tensor([[80.0, 80.0, 80.0]])
    good = torch.tensor([[-80.0, 80.0, 80.0]])
    silent = torch.full_like(good, -80.0)
    assert (
        first_utility(false_then_right, truth)
        < first_utility(silent, truth)
        < first_utility(good, truth)
    )


def test_completion_calibration_and_policy_test_scenes_are_disjoint():
    from mini_workbench.everyday import completion, confirm, decision

    banks = [
        completion.FIT_BANKS,
        completion.VALIDATION,
        confirm.BANKS,
        score.LAYOUTS,
        completion.TEST,
        decision.EXTRA,
        decision.CALIBRATE,
        decision.FINAL,
    ]
    assert len(set().union(*banks)) == sum(map(len, banks))
    assert text.TRAIN + text.PLAIN + 2 == text.TOTAL - 2


def test_streaming_stop_uses_only_observed_prefix_and_fires_once():
    from mini_workbench.completion.audit import Rule, crossings
    from mini_workbench.everyday import completion, decision
    from mini_workbench.followup.policy import Output

    n = 3
    rng = torch.Generator().manual_seed(102)
    goal = torch.randn((n, 24), generator=rng)
    feedback = torch.randn((n, 1, 8), generator=rng)
    logits = torch.tensor(
        [
            [4.0, -2.0, 5.0, 5.0, 5.0, 5.0],
            [4.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [-5.0, -2.0, -5.0, -4.0, -3.0, 4.0],
        ]
    )
    frames = [
        Output(
            torch.zeros(n, 1, 4),
            torch.randn((n, 128), generator=rng),
            l[:, None],
            torch.randn((n, 1, 5), generator=rng),
            torch.randn((n, 1, 64, 4), generator=rng),
            None,
        )
        for l in logits.T
    ]
    x = torch.stack([completion.evidence(o, feedback, goal) for o in frames], 1)
    batch = completion.Batch(
        x, logits.sigmoid().numpy(), np.zeros_like(logits.numpy(), bool), np.arange(n), goal
    )
    heads = [completion.StopHead(x.size(-1), False).eval() for _ in range(2)]
    rule = Rule(0.9, 3)
    for name, p in decision.signals(batch, heads).items():
        stream = decision.Detector(heads, name, rule, n)
        signals = []
        for t, out in enumerate(frames):
            value, fired = stream.step(out, feedback, goal)
            np.testing.assert_allclose(value, p[:, t], atol=1e-6)
            signals.append(fired)
        np.testing.assert_array_equal(stream.gate.tick, crossings(p, rule))
        assert (np.stack(signals).sum(0) <= 1).all()
        if name == "actor":
            assert stream.gate.tick.tolist() == [4, 2, -1]


def test_recurrent_verifier_is_causal():
    from mini_workbench.everyday.completion import StopHead

    head = StopHead(12, True)
    x = torch.randn((4, 7, 12))
    full, _ = head(x)
    state = None
    for t in range(x.shape[1]):
        single, state = head(x[:, t : t + 1], state)
        torch.testing.assert_close(single[:, 0], full[:, t])


def test_abstention_calibration_never_uses_test_prompts_or_omissions():
    from mini_workbench.everyday import support

    job = fit.Job(203, 3, "extended", "small", False)
    codes = torch.randn(len(task.TASKS), text.TOTAL, fit.DIM)
    original = support.calibrate(job, codes)
    codes[job.omissions] = torch.nan
    codes[:, text.TRAIN : text.TRAIN + text.PLAIN] = torch.nan
    updated = support.calibrate(job, codes)
    torch.testing.assert_close(original.inverse, updated.inverse)
    assert original.limit == updated.limit
    assert not updated.accepts(torch.full((1, fit.DIM), 1e5)).item()
