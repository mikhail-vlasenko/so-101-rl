"""Control and safety for SO-101 motion, independent of any policy loader.

ArmLoop streams clamped raw commands and reads back the encoders. The servo
firmware runs the physical profile. The shared CPU profile estimates its
state for observations in policy time.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.control.controller_state import controller_state
from src.control.servo_profile import ServoProfile
from src.control.servo_target import ServoTargetLimiter
from src.control.units import max_raw_delta_per_step

from ..twin.constants import (
    FOLDED_REST_QPOS,
    SERVO_ACCEL,
    SERVO_SPEED,
)
from ..twin.control import clamp_raw_delta, stream_sub_targets
from ..twin.mapping import FOLLOWER_CALIBRATION_PATH, JointMaps

if TYPE_CHECKING:
    from ..twin.servo_io import ServoBus

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CAL = FOLLOWER_CALIBRATION_PATH

# Tolerance (rad) on the boot-pose calibration check: encoder noise and
# resting-against-a-limit poses may read slightly past the XML joint range.
INIT_RANGE_SLACK = 0.05


def load_lift_config() -> dict:
    """Resolve the CPU lift scene, command timing and rest pose."""
    with initialize_config_dir(config_dir=str(REPO_ROOT / "conf"), version_base=None):
        cfg = compose(config_name="config")
    return OmegaConf.to_container(cfg.lift_env, resolve=True)


class ArmLoop:
    """Control-loop state + per-tick command shaping for a real-arm rollout.

    Construct before `bus.connect()` (validates arguments, touches no
    hardware), then call `boot()` at the start of each episode,
    `tick(action)` once per policy step, and `end_episode()` in the episode's
    finally block. `qpos`, `qvel` (sim-time units) and `prev_actions` hold the
    state the task script needs to build observations.
    """

    def __init__(self, model: mujoco.MjModel, n_substeps: int, jm: JointMaps,
                 bus: ServoBus, action_scale: float, prev_actions_n: int,
                 execute: bool, ema_alpha: float, slow: float, interp_hz: float,
                 qpos_bias: np.ndarray, compliance: np.ndarray):
        assert 0.0 < ema_alpha <= 1.0, f"ema_alpha must be in (0, 1], got {ema_alpha}"
        assert slow >= 1.0, f"slow must be >= 1, got {slow}"
        self.bus = bus
        self.n_joints = len(jm.items)
        self.limiter = ServoTargetLimiter(model, action_scale, jm=jm,
                                          qpos_bias=qpos_bias, compliance=compliance)
        self.profile = ServoProfile(self.n_joints)
        self.n_substeps = n_substeps
        self.ctrl_target: np.ndarray | None = None
        self.xml_low, self.xml_high = self.limiter.low, self.limiter.high
        self.action_scale = self.limiter.action_scale
        self.execute = execute
        self.ema_alpha = ema_alpha

        # Slowing down changes bus pacing. Feedback stays in simulation time.
        self.control_dt = float(model.opt.timestep) * n_substeps
        self.control_hz = 1.0 / self.control_dt
        self.wall_tick = slow * self.control_dt
        self.max_raw_delta = self.limiter.max_raw_delta
        # Interpolation spans the (possibly dilated) wall tick at ~interp_hz,
        # so slower rollouts stream proportionally more, smaller sub-targets.
        self.n_interp = max(1, int(round(interp_hz * self.wall_tick)))
        self.sub_dt = self.wall_tick / self.n_interp
        # Absolute end-of-streaming deadline (monotonic clock) for the current
        # tick, anchored on the first tick and advanced by wall_tick each tick.
        # Streaming paces only up to it, so the work between ticks (encoder
        # read, predict, lockstep sim, logging) shrinks the next streaming
        # window instead of stretching the start-to-start period — the
        # realized control rate holds control_hz instead of drifting slow.
        self._stream_deadline: float | None = None

        self.prev_actions = np.zeros((int(prev_actions_n), self.n_joints), dtype=np.float32)
        self._action_ema: np.ndarray | None = None
        self.qpos: np.ndarray | None = None
        self.qvel: np.ndarray | None = None
        # Per-tick latency telemetry (ms), set by tick(); NaN until first tick.
        self.last_stream_ms = float("nan")
        self.last_read_ms = float("nan")
        # Streaming window this tick actually got (wall_tick minus the
        # inter-tick overhead) — the headroom gauge before the loop saturates.
        self.last_window_ms = float("nan")

    @property
    def prev_raw_target(self) -> np.ndarray | None:
        return self.limiter.previous_raw

    def boot(self) -> np.ndarray:
        """Begin an episode from the arm's current pose.

        The serial connection may stay open across episodes.  Every call
        resets all policy-facing control history and the wall-clock streaming
        schedule before enabling torque, so an interactive session has the
        same boot observation and first-tick behavior as a fresh process.
        Returns the boot qpos (rad).
        """
        raw0 = self.bus.read_all()
        qpos = self.limiter.decode(raw0)
        if not (np.all(qpos >= self.xml_low - INIT_RANGE_SLACK)
                and np.all(qpos <= self.xml_high + INIT_RANGE_SLACK)):
            raise SystemExit(
                "ABORT: initial qpos outside MuJoCo joint range; check calibration."
            )
        self.prev_actions.fill(0.0)
        self._action_ema = None
        self._stream_deadline = None
        self.last_stream_ms = float("nan")
        self.last_read_ms = float("nan")
        self.last_window_ms = float("nan")
        if self.execute:
            self.bus.start_calibrated_hold(raw0)
        self.limiter.previous_raw = raw0.copy()
        self.ctrl_target = qpos.copy()
        self.profile.reset(qpos)
        self.qpos = qpos
        self.qvel = np.zeros(self.n_joints, dtype=np.float64)
        return qpos

    def controller_obs(self) -> np.ndarray:
        """Command/profile estimate in policy time, including when slowed."""
        return controller_state(self.qpos, self.ctrl_target,
                                self.profile.pos, self.profile.vel)

    def end_episode(self, rest: dict | None = None,
                    should_stop: Callable[[], bool] | None = None) -> None:
        """Park only on normal completion. Interruptions cancel any outstanding
        target by holding a fresh encoder reading. Disconnect preserves torque."""
        if not self.execute:
            return
        parked = False
        try:
            if rest is not None and should_stop is not None and not should_stop():
                print("Returning arm to folded rest pose...")
                parked = self.return_to_rest(
                    np.asarray(FOLDED_REST_QPOS), rest["duration_s"],
                    rest["action_scale"], rest["settle_s"], should_stop)
        finally:
            if not parked:
                self._write_raw(self.bus.read_all())
            print("Torque stays ON. Stay with the arm and support it before releasing.")

    def set_execute(self, execute: bool) -> None:
        """Select the next episode's mode without changing the existing hold."""
        self.execute = bool(execute)

    def return_to_rest(self, rest_qpos: np.ndarray, duration_s: float,
                       rest_action_scale: float, settle_s: float,
                       should_stop: Callable[[], bool]) -> bool:
        """Gently drive an executable episode to a folded resting pose.

        The joint-space cosine ramp has zero endpoint velocity. Each waypoint
        is additionally constrained by a raw-unit delta derived from
        ``rest_action_scale`` and uses the normal sub-target servo stream. The
        final-target loop handles a clamp-limited ramp without stopping short.
        Torque remains enabled at the final target.
        Returns false if a stop request aborts the move between streamed ticks.
        """
        if not self.execute:
            return True
        rest_qpos = np.asarray(rest_qpos, dtype=np.float64)
        if rest_qpos.shape != (self.n_joints,):
            raise ValueError(
                f"rest_qpos must be ({self.n_joints},), got {rest_qpos.shape}")
        if not (np.all(rest_qpos >= self.xml_low)
                and np.all(rest_qpos <= self.xml_high)):
            raise ValueError("rest_qpos is outside the MuJoCo joint range")
        if duration_s <= 0.0:
            raise ValueError(f"duration_s must be positive, got {duration_s}")
        if rest_action_scale <= 0.0:
            raise ValueError(
                f"rest_action_scale must be positive, got {rest_action_scale}")
        if settle_s < 0.0:
            raise ValueError(f"settle_s must be non-negative, got {settle_s}")
        assert self.qpos is not None and self.prev_raw_target is not None, \
            "boot must run before return_to_rest"

        start_qpos = self.qpos.copy()
        final_raw = self.limiter.encode(rest_qpos)
        max_delta = max_raw_delta_per_step(rest_action_scale)
        n_steps = max(1, int(round(duration_s / self.control_dt)))
        phase = np.linspace(0.0, np.pi, n_steps + 1)[1:]
        blend = (1.0 - np.cos(phase)) / 2.0
        targets = start_qpos[None, :] + blend[:, None] * (
            rest_qpos - start_qpos)[None, :]

        for target_qpos in targets:
            if should_stop():
                return False
            self._stream_rest_target(
                self.limiter.encode(target_qpos), max_delta)
        while not np.array_equal(self.prev_raw_target, final_raw):
            if should_stop():
                return False
            self._stream_rest_target(final_raw, max_delta)
        for _ in range(int(round(settle_s / self.control_dt))):
            if should_stop():
                return False
            self._stream_rest_target(final_raw, max_delta)
        self.qvel.fill(0.0)
        return True

    def _stream_rest_target(self, requested_raw: np.ndarray,
                            max_delta: int) -> None:
        target_raw = clamp_raw_delta(
            self.prev_raw_target, requested_raw, max_delta)
        stream_sub_targets(
            self.prev_raw_target,
            target_raw,
            self.n_interp,
            self.sub_dt,
            self._write_raw,
        )
        self.limiter.previous_raw = target_raw
        self.qpos = self.limiter.decode(self.bus.read_all())

    def _write_raw(self, raw: np.ndarray) -> None:
        if self.execute:
            self.bus.write_all(raw, SERVO_SPEED, SERVO_ACCEL)

    def scripted_target(self, previous_raw: np.ndarray, desired_raw: np.ndarray) -> np.ndarray:
        """Plan a scripted waypoint as a bounded action without touching the bus."""
        return self.limiter.scripted_target(previous_raw, desired_raw)

    def tick(self, action: np.ndarray, *,
             preview_packet: Callable[[np.ndarray], None] | None = None) -> np.ndarray:
        """Shape and execute one policy action; paces sub-target streaming to
        an absolute per-tick deadline (start-to-start period = wall tick),
        then reads the arm back into qpos/qvel. Returns the (clipped,
        EMA-smoothed) action actually applied — log this one."""
        # Offline replay streams to an observer without sleeping or writing.
        if preview_packet is not None and self.execute:
            raise ValueError("Packet preview requires torque-free replay")
        # EMA is an explicit hardware-only override. The default bypasses it.
        if self.ema_alpha != 1.0:
            action = np.clip(action.astype(np.float64), -1.0, 1.0)
            if self._action_ema is not None:
                action = self.ema_alpha * action + (1.0 - self.ema_alpha) * self._action_ema
            self._action_ema = action

        previous_raw = self.prev_raw_target
        action, self.ctrl_target, _ = self.limiter.policy_tick(
            self.ctrl_target, action, self.prev_actions, self.profile, self.n_substeps)
        now = time.monotonic()
        if self._stream_deadline is None:
            # First tick: anchor the schedule; stream over the full wall tick.
            self._stream_deadline = now + self.wall_tick
        elif now >= self._stream_deadline:
            # The work between ticks overran the entire streaming window (a
            # stall, not normal overhead). Re-anchor at `now` and drop the
            # schedule debt instead of bursting to catch up: back-to-back
            # ticks would move the arm a full per-tick raw delta in far less
            # than a tick of wall time.
            self._stream_deadline = now
        window = self._stream_deadline - now
        # On a zero window, one immediate write of the final target — not
        # n_interp back-to-back bus writes.
        n_interp = self.n_interp if window > 0.0 else 1
        t0 = time.perf_counter()
        if preview_packet is None:
            stream_sub_targets(previous_raw, self.prev_raw_target, n_interp,
                               window / n_interp, self._write_raw)
        else:
            stream_sub_targets(previous_raw, self.prev_raw_target, self.n_interp, 0, preview_packet)
        self.last_stream_ms = (time.perf_counter() - t0) * 1e3
        self.last_window_ms = window * 1e3
        self._stream_deadline += self.wall_tick

        t0 = time.perf_counter()
        raw = self.bus.read_all()
        self.last_read_ms = (time.perf_counter() - t0) * 1e3
        new_qpos = self.limiter.decode(raw)
        # Divide by the SIM tick, not the wall tick: when slowed the arm
        # covers the same per-tick delta in more wall time, and sim-time
        # velocities are what the policy saw in training.
        self.qvel = (new_qpos - self.qpos) / self.control_dt
        self.qpos = new_qpos
        return action
