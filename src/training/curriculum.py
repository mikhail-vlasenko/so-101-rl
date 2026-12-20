"""Success-gated ramps for the start distribution, then reward and DR.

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
    c = w.curriculum
    if not c.enabled:
        return
    if not 0 < c.threshold <= 1:
        raise ValueError("Expected 0 < lift.curriculum.threshold <= 1")
    if type(c.window_updates) is not int or c.window_updates < 1:
        raise ValueError("Expected a positive integer for lift.curriculum.window_updates")
    if type(c.ramp_updates) is not int or c.ramp_updates < 2:
        raise ValueError("A gradual ramp requires at least two updates")
    if type(c.easy_start_updates) is not int or c.easy_start_updates < 0 or c.easy_start_updates == 1:
        raise ValueError("Choose zero or at least two lift.curriculum.easy_start_updates")


def progress(w, iteration, steps, elapsed, longest):
    """Fraction for the global LR schedule, or None to stop before the next rollout."""
    if w.total_steps is not None:
        return steps/w.total_steps if steps < w.total_steps else None
    if w.updates is not None:
        return iteration/max(1, w.updates-1) if iteration < w.updates else None
    return elapsed/w.seconds if elapsed+longest < w.seconds else None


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
        self.easy_passed_at = None
        self.passed_at = None

    def easy_count(self, iteration):
        length = self.settings.easy_start_updates
        if not length:
            return 0
        if self.easy_passed_at is None:
            return self.worlds
        remaining = max(0, length - (iteration - self.easy_passed_at))
        return round(self.worlds*remaining/length)

    def level(self, iteration):
        if self.passed_at is None:
            return 0.
        return min(1., (iteration-self.passed_at)/self.settings.ramp_updates)

    def position(self, easy_fraction, level):
        # One equal interval per enabled transition, independent of gate wait time.
        easy = self.settings.easy_start_updates > 0
        progress = (1-easy_fraction+level)/2 if easy else level
        if easy_fraction:
            stage = "close" if easy_fraction == 1 else "mixed"
        elif not level:
            stage = "workspace"
        else:
            stage = "target" if level == 1 else "ramp"
        return dict(curriculum_progress=progress, stage=stage)

    def sort_position(self, level):
        stage = "target" if level == 1 else "mix_layouts" if level else "fixed_layout"
        return dict(curriculum_progress=level, stage=stage)

    def observe_trays(self, iteration, row):
        # HOLD is easier and a policy always going to one side can still
        # score 2/3 overall. Neither should unlock the shuffled layouts.
        if self.passed_at is not None:
            return None
        self.lifts.append((row["teal_tray_success"], row["orange_tray_success"]))
        if len(self.lifts) < self.lifts.maxlen:
            return None
        rate = min(map(sum, zip(*self.lifts)))/len(self.lifts)
        if rate >= self.settings.threshold:
            self.passed_at = iteration
        return rate

    def observe(self, iteration, success):
        easy = self.easy_count(iteration)
        if easy and self.easy_passed_at is not None:
            return None  # Mixed rollouts count toward neither gate.
        # Every world contributes one episode, regardless of early termination.
        # Recover integer counts from the existing float32 rollout metric.
        self.lifts.append(round(success*self.worlds))
        if len(self.lifts) < self.lifts.maxlen:
            return None
        rate = sum(self.lifts)/(len(self.lifts)*self.worlds)
        if self.passed_at is None and rate >= self.settings.threshold:
            if easy:
                self.easy_passed_at = iteration
                self.lifts.clear()
            else:
                self.passed_at = iteration
        return rate
