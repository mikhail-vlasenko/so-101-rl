"""Success-gated ramps for reward and DR from workspace starts.

The saved settings are the destination. Only the live simulator's
private copy changes, between complete rollouts, leaving PPO, optimizer
moments, exploration and the captured physics graph intact.
"""
from collections import deque

from src.tasks.lift import dense_ceiling


def validate(w):
    if w.updates is not None and w.total_steps is not None:
        raise ValueError("Choose either lift.total_steps or lift.updates")
    for value in (w.total_steps, w.updates):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("lift.total_steps and lift.updates must be positive integers or null")
    if w.ppo.lr <= 0 or w.ppo.final_lr <= 0:
        raise ValueError("lift.ppo.lr and lift.ppo.final_lr must be positive")
    if type(w.ppo.lr_steps) is not int or w.ppo.lr_steps < 1:
        raise ValueError("lift.ppo.lr_steps must be a positive integer")
    c = w.curriculum
    if not c.enabled:
        return
    if not 0 < c.threshold <= 1:
        raise ValueError("Expected 0 < lift.curriculum.threshold <= 1")
    if type(c.window_updates) is not int or c.window_updates < 1:
        raise ValueError("Expected a positive integer for lift.curriculum.window_updates")
    if type(c.ramp_updates) is not int or c.ramp_updates < 2:
        raise ValueError("A gradual ramp requires at least two updates")


def progress(w, iteration, steps, elapsed, longest):
    """Fraction of the configured budget, or None to stop before the next rollout."""
    if w.total_steps is not None:
        return steps/w.total_steps if steps < w.total_steps else None
    if w.updates is not None:
        return iteration/max(1, w.updates-1) if iteration < w.updates else None
    return elapsed/w.seconds if elapsed+longest < w.seconds else None


def lr_fraction(w, iteration, steps):
    """Step- or update-based LR decay fraction in [0, 1], independent of wall-clock time."""
    if w.total_steps is not None:
        return min(1., steps/w.total_steps)
    if w.updates is not None:
        return min(1., iteration/max(1, w.updates-1))
    return min(1., steps/w.ppo.lr_steps)


def apply_level(env, target, level):
    """Apply absolute fractions of the targets, never compound previous updates."""
    live = env.w
    env.randomization = level
    for key, base in target.curriculum.basic.items():
        live.reward[key] = (1-level)*base + level*target.reward[key]
    for key in ("table", "table_per_n", "slide_per_m", "narrow"):
        live.reward[key] = level*target.reward[key]
    if env.terminate:
        env.tick_cost = dense_ceiling(live.reward)
    live.dr.scale = level*target.dr.scale
    if live.latency.enabled:
        for key in ("camera_ms", "encoder_ms", "command_ms"):
            live.latency[key] = [level*x for x in target.latency[key]]
        live.latency.drop_probability = level*target.latency.drop_probability


class Curriculum:
    def __init__(self, w):
        self.settings = w.curriculum
        self.worlds = w.worlds
        self.lifts = deque(maxlen=self.settings.window_updates)
        self.passed_at = None

    def level(self, iteration):
        if self.passed_at is None:
            return 0.
        return min(1., (iteration-self.passed_at)/self.settings.ramp_updates)

    def position(self, level):
        stage = "target" if level == 1 else "ramp" if level else "workspace"
        return dict(curriculum_progress=level, stage=stage)

    def sort_position(self, level):
        stage = "target" if level == 1 else "mix_layouts" if level else "fixed_layout"
        return dict(curriculum_progress=level, stage=stage)

    def observe_layout(self, iteration, rates):
        # Gate on the weakest rolling command, not the aggregate or a
        # mean of minima. Keep the same set of commands for the full window.
        if self.passed_at is not None:
            return None
        self.lifts.append(rates)
        if len(self.lifts) < self.lifts.maxlen:
            return None
        rate = min(map(sum, zip(*self.lifts, strict=True)))/len(self.lifts)
        if rate >= self.settings.threshold:
            self.passed_at = iteration
        return rate

    def observe(self, iteration, success):
        # Every world contributes one episode, regardless of early termination.
        # Recover integer counts from the existing float32 rollout metric.
        self.lifts.append(round(success*self.worlds))
        if len(self.lifts) < self.lifts.maxlen:
            return None
        rate = sum(self.lifts)/(len(self.lifts)*self.worlds)
        if self.passed_at is None and rate >= self.settings.threshold:
            self.passed_at = iteration
        return rate


class GoalCurriculum:
    """Per-goal performance-gated distractor mixing with a step-based fallback floor."""

    def __init__(self, w, gate_keys):
        self.settings = w.curriculum
        self.gate_keys = tuple(gate_keys)
        self.windows = {name: deque(maxlen=self.settings.window_updates) for name, _ in self.gate_keys}
        self.passed_at = {name: None for name, _ in self.gate_keys}

    def levels(self, iteration, fallback=0.0):
        out = []
        for name, _ in self.gate_keys:
            passed = self.passed_at[name]
            gated = 0.0 if passed is None else min(1.0, (iteration - passed) / self.settings.ramp_updates)
            out.append(max(fallback, gated))
        return out

    def observe(self, iteration, metrics_row):
        promoted = []
        for name, key in self.gate_keys:
            if self.passed_at[name] is not None or key not in metrics_row:
                continue
            window = self.windows[name]
            window.append(float(metrics_row[key]))
            if len(window) == window.maxlen and sum(window) / len(window) >= self.settings.threshold:
                self.passed_at[name] = iteration
                promoted.append((name, sum(window) / len(window)))
        return promoted

    @property
    def passed_count(self):
        return sum(1 for v in self.passed_at.values() if v is not None)
