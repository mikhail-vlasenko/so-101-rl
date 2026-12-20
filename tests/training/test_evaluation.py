"""CPU checks for physical event timing across wrist and drawer evaluations."""
from types import SimpleNamespace

import torch

from research import drawer_audit
from src.evaluation.metrics import hold_events, jaw_events
from src.evaluation.replay import trial
from src.evaluation.rollout import reset_trial
from src.tasks.lift import hold_progress


def test_hold_matches_online_timer_even_when_lost_mid_tick():
    # Exhaust every two-tick hold in three ticks of three physics steps.
    high = (torch.arange(512)[None] & (1 << torch.arange(9)[:, None])) != 0
    first, longest, retained = hold_events(high, 6)
    streak = torch.zeros(high.size(1), dtype=torch.int)
    success = streak.bool()
    for tick, samples in enumerate(high.split(3), start=1):
        streak, won = hold_progress(streak, samples, 6)
        success |= won
        torch.testing.assert_close(first <= tick*3, success)
    torch.testing.assert_close(retained, streak >= 6)
    torch.testing.assert_close(longest >= 6, success)
    assert first[0b001111110] == 7
    assert longest[0b001111110] == 6
    assert not retained[0b001111110]


def test_empty_requires_whole_unloaded_tick_and_later_reopen():
    jaw = torch.tensor([[.0, .0], [.2, .2], [.0, .0], [.2, .1]])
    grip = torch.zeros(8, 2, dtype=torch.bool)
    grip[1, 1] = True
    empty, retry = jaw_events(jaw, grip, .05)
    assert empty.tolist() == [1, 3]
    assert retry.tolist() == [2, 5]


def test_paired_reset_restarts_every_random_stream():
    streams = [torch.Generator() for _ in range(3)]

    def draw():
        return torch.stack([torch.rand(4), *(torch.rand(4, generator=g) for g in streams)])

    starts = []
    env = SimpleNamespace(w=SimpleNamespace(eval_seed=15), reset=lambda: starts.append(draw()),
                          dynamics=SimpleNamespace(seed=streams[0].manual_seed),
                          noise_model=SimpleNamespace(generator=streams[1]),
                          latency=SimpleNamespace(seed=streams[2].manual_seed))
    with torch.random.fork_rng(devices=[]):
        reset_trial(env)
        draw()
        reset_trial(env)
    torch.testing.assert_close(starts[0], starts[1], rtol=0, atol=0)


class Trace:
    """One successful retry and one miss. A late strike follows the win."""

    dynamics = noise_model = latency = None
    n, steps, limit, required = 2, 2, 5, 4
    model = SimpleNamespace(opt=SimpleNamespace(timestep=.25))
    w = SimpleNamespace(seed=11, eval_seed=15, episode_ticks=limit, horizon=10,
                        hold_ticks=2, recovery=SimpleNamespace(empty_rad=.05))
    joints = [0]

    def reset(self):
        self.tick = 0
        self.actions = self.rgb = self.q = torch.zeros(self.n, 1)
        self.streak = torch.zeros(self.n, dtype=torch.int)
        self.success = self.streak.bool()
        self.overflow = self.streak.clone()
        self.table_peak_n = self.streak.float()
        self.drawer = SimpleNamespace(contact=self.streak.bool(), opened=self.streak.bool())
        self.commands = []

    def observe(self):
        return self.q, None

    def step(self, action):
        self.commands.append(action.clone())
        self.tick += 1
        self.q.fill_(.2 if self.tick == 2 else .0)
        self.high = torch.zeros(self.steps, self.n, dtype=torch.bool)
        self.high[:, 0] = self.tick in (3, 4)
        self.streak, won = hold_progress(self.streak, self.high, self.required)
        self.success |= won
        self.table_peak_n = torch.tensor([100. if self.tick == 5 else 1., 0.])
        self.table_contact = self.table_peak_n > 0
        if self.tick == 5:
            self.overflow[0] = 1

    def substeps(self):
        return None, self.high, self.high

    def check(self):
        assert self.tick == self.limit


def test_replay_and_drawer_use_distinct_diagnostic_cutoffs():
    actor = SimpleNamespace(mean=lambda rgb, state: state,
                            distribution=lambda rgb, state: (state, state))
    net = SimpleNamespace(episode=lambda: actor, rho=.9)
    with torch.random.fork_rng(devices=[]):
        env = Trace()
        _, replay = trial(env, net, sample=False)
        rng = torch.get_rng_state()
        trial(env, net, sample=True)
        assert torch.equal(torch.get_rng_state(), rng)
        sampled = torch.stack(env.commands)
        trial(env, net, sample=True)
        torch.testing.assert_close(torch.stack(env.commands), sampled)
        drawer, wins = drawer_audit.trial(Trace(), net)
    assert replay["ten"].tolist() == wins.tolist() == [True, False]
    # The short horizon exceeds the deadline. Missing holds remain failures.
    assert replay["short"].tolist() == [True, False]
    assert replay["recovered"].tolist() == [True, False]
    assert replay["peak_n"].tolist() == [1., 0.]
    assert replay["solver_limit"].tolist() == [True, False]
    assert drawer["solver_limit"] == drawer["at_end"] == 0
    assert drawer["two_s"] == 0 and drawer["one_s"] == 1
    assert drawer["median_s"] == 2.
