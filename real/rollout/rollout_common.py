"""Shared real-arm rollout core.

Everything that must behave identically across every policy rollout script
lives here: Hydra config composition, policy loading with the obs-dim check,
the common CLI arguments, the boot-time calibration sanity check, and — most
importantly — the per-tick command shaping in `ArmLoop.tick`:

    clip → EMA → prev-actions buffer → action_to_target (raw-unit quantization
    + stiction deadzone, exactly matching training) → rad_to_raw → per-tick raw
    clamp → sub-target streaming across the (possibly --slow-dilated) wall tick
    → encoder read-back → sim-time qvel.

Task scripts (rollout_lift, rollout_real) own only what genuinely differs:
observation construction, termination, and logging/plots. When a sim-to-real
shaping fix lands, it lands here once and every rollout gets it.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import signal
import time
from pathlib import Path

import mujoco
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from stable_baselines3 import PPO

from src.bps import BPSConfig, validate_checkpoint_bps
from src.checkpoints import resolve_model_path
from src.controller_state import controller_state
from src.servo_profile import ServoProfile
from src.units import action_to_target, max_joint_speed_rad_s, max_raw_delta_per_step

from ..calib.compliance import encoder_raw_to_true, true_to_encoder_raw
from ..twin.constants import (
    FOLDED_REST_QPOS,
    INTERP_HZ,
    SERVO_ACCEL,
    SERVO_POSITION_DEADZONE,
    SERVO_POSITION_KP,
    SERVO_SPEED,
    SERVO_TORQUE_LIMIT,
)
from ..twin.control import clamp_raw_delta, stream_sub_targets
from ..twin.mapping import FOLLOWER_CALIBRATION_PATH, JointMaps
from ..twin.servo_io import ServoBus

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CAL = FOLLOWER_CALIBRATION_PATH

# Tolerance (rad) on the boot-pose calibration check: encoder noise and
# resting-against-a-limit poses may read slightly past the XML joint range.
INIT_RANGE_SLACK = 0.05


def load_env_cfg(env_name: str) -> tuple[dict, int, bool, tuple[int, ...]]:
    """Compose the full Hydra config with env=<env_name> so ${action_scale}
    (and any other top-level interpolations) resolve. Returns
    (env cfg dict, prev_actions_n, marker_include_rot, history_taps); the
    latter three affect obs dim and must match the trained policy."""
    with initialize_config_dir(config_dir=str(REPO_ROOT / "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=[f"env={env_name}"])
    env_cfg = OmegaConf.to_container(cfg[f"{env_name}_env"], resolve=True)
    return (env_cfg,
            int(cfg.prev_actions_n), bool(cfg.marker_include_rot),
            tuple(int(t) for t in cfg.history_taps))


def add_common_args(p: argparse.ArgumentParser, default_xml: Path,
                    default_max_steps: int) -> None:
    """CLI arguments every rollout script shares."""
    p.add_argument("--model", default="latest",
                   help="'latest' (newest checkpoint), 'best', or a path to a .zip")
    p.add_argument("--execute", action="store_true",
                   help="Actually send servo commands. Default: dry-run.")
    p.add_argument("--max-steps", type=int, default=default_max_steps)
    p.add_argument("--ema-alpha", type=float, default=1.0,
                   help="EMA smoothing on policy action: a_t = alpha*a + (1-alpha)*a_{t-1}. "
                        "1.0 = off (default), lower = smoother but laggier.")
    p.add_argument("--slow", type=float, default=1.0,
                   help="Time-dilation factor >= 1: stretch each control tick "
                        "to slow*control_dt of wall time, so the arm executes "
                        "the same per-tick position deltas at 1/slow physical "
                        "speed. Observations stay in sim-time units (qvel uses "
                        "the sim tick), so the policy sees its training "
                        "distribution — no retraining needed.")
    p.add_argument("--interp-hz", type=float, default=INTERP_HZ,
                   help="Rate at which interpolated sub-targets are written to "
                        "the bus between policy ticks. Linearly slides from the "
                        "previous commanded target to the new one across each "
                        "control period, so the servo's trapezoidal trajectory "
                        "tracks a moving setpoint instead of restarting from "
                        "rest every tick. Set to the control rate (15) to "
                        "disable.")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--xml", default=str(default_xml))
    p.add_argument("--cal", default=str(DEFAULT_CAL))
    p.add_argument("--stream-port", type=int, default=None,
                   help="Serve the sim view as MJPEG on this port "
                        "(http://host:PORT/stream); used by the web panel.")


def load_policy(model_arg: str, log_dir: Path, expected_obs: int,
                bps_config: BPSConfig | None = None) -> PPO:
    """Resolve and load a checkpoint, failing loud on an obs-dim mismatch."""
    model_path = resolve_model_path(model_arg, str(log_dir))
    print(f"loading model: {model_path}")
    # Force CPU: at batch size 1 this MLP infers in ~0.2 ms on CPU, faster than
    # the GPU once the host<->device copy is counted, and it skips the one-time
    # ~90 ms CUDA warmup. The rollout never benefits from the GPU at this size.
    policy = PPO.load(model_path, device="cpu")
    assert policy.observation_space.shape[0] == expected_obs, (
        f"Obs dim mismatch: model expects {policy.observation_space.shape}, "
        f"env produces {expected_obs}-dim."
    )
    if bps_config is not None:
        validate_checkpoint_bps(policy, bps_config)
    return policy


def install_sigint_flag() -> dict:
    """Ctrl-C sets a flag instead of raising, so the control loop exits at a
    tick boundary and can hold the measured pose without parking."""
    stopped = {"flag": False}

    def stop(_sig, _frame) -> None:
        stopped["flag"] = True

    signal.signal(signal.SIGINT, stop)
    return stopped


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
        self.jm = jm
        self.bus = bus
        self.n_joints = len(jm.items)
        self.direction = np.ones(self.n_joints, dtype=np.int8)  # verified via twin: no inversions
        # Encoder -> true-angle model from real/calib/calibrate_qpos.py (see real/calib/compliance.py):
        #   theta_true = theta_enc - qpos_bias - compliance * tau_grav(theta_enc - qpos_bias)
        # The constant bias plus the load-dependent gravity deflection are applied on
        # every read so the policy sees the true joint angle it trained on (and the same
        # frame the bias-corrected camera extrinsics assume), and inverted on every
        # write. The deflection needs the arm's gravity torque, so keep a private
        # MjData to evaluate qfrc_bias without touching any sim/viewer state.
        self.qpos_bias = np.asarray(qpos_bias, dtype=np.float64)
        self.compliance = np.asarray(compliance, dtype=np.float64)
        assert self.qpos_bias.shape == (self.n_joints,), \
            f"qpos_bias must be ({self.n_joints},), got {self.qpos_bias.shape}"
        assert self.compliance.shape == (self.n_joints,), \
            f"compliance must be ({self.n_joints},), got {self.compliance.shape}"
        self._model = model
        self._grav_data = mujoco.MjData(model)
        self.profile = ServoProfile(self.n_joints)
        self.n_substeps = n_substeps
        self._profile_dt = float(model.opt.timestep)
        self.ctrl_target: np.ndarray | None = None
        self.xml_low, self.xml_high = jm.xml_low(), jm.xml_high()
        self.action_scale = action_scale
        self.execute = execute
        self.ema_alpha = ema_alpha
        self.slow = slow

        # Control period is (timestep * n_substeps) — same definition the sim
        # env uses. The wall tick is sim time stretched by --slow; the policy
        # and all observations keep working in sim time (control_dt).
        self.control_dt = float(model.opt.timestep) * n_substeps
        self.control_hz = 1.0 / self.control_dt
        self.wall_tick = slow * self.control_dt
        self.max_raw_delta = max_raw_delta_per_step(action_scale)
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

        self._prev_actions_n = int(prev_actions_n)
        self.prev_actions = np.zeros((self._prev_actions_n, self.n_joints), dtype=np.float32)
        self._action_ema: np.ndarray | None = None
        self.prev_raw_target: np.ndarray | None = None
        self.qpos: np.ndarray | None = None
        self.qvel: np.ndarray | None = None
        # Per-tick latency telemetry (ms), set by tick(); NaN until first tick.
        self.last_stream_ms = float("nan")
        self.last_read_ms = float("nan")
        # Streaming window this tick actually got (wall_tick minus the
        # inter-tick overhead) — the headroom gauge before the loop saturates.
        self.last_window_ms = float("nan")

    def describe(self) -> str:
        return (f"execute={self.execute} {self.control_hz:.1f}Hz "
                f"action_scale={self.action_scale} ema={self.ema_alpha} "
                f"slow={self.slow}x (max joint speed "
                f"{max_joint_speed_rad_s(self.action_scale, self.control_hz) / self.slow:.2f} rad/s, "
                f"raw clamp ±{self.max_raw_delta}/tick, "
                f"torque≤{SERVO_TORQUE_LIMIT / 10:.0f}%stall, "
                f"{self.n_interp} sub-targets/tick @ {1.0 / self.sub_dt:.0f} Hz, "
                f"qpos_bias≤{np.degrees(np.abs(self.qpos_bias)).max():.1f}deg, "
                f"compliance≤{np.degrees(np.abs(self.compliance)).max():.0f}deg/N·m)")

    def _encoder_to_true(self, raw: np.ndarray) -> np.ndarray:
        """Encoder raw -> true joint angle (rad):
        theta_true = theta_enc - bias - compliance * tau_grav(theta_enc - bias)."""
        return encoder_raw_to_true(
            self._model, self._grav_data, self.jm, self.direction, raw,
            self.qpos_bias, self.compliance)

    def _true_to_encoder_raw(self, qpos_true: np.ndarray) -> np.ndarray:
        """True joint target (rad) -> encoder raw. Inverts _encoder_to_true so a hold
        target round-trips to the present raw: recover the bias-corrected encoder pose
        whose gravity deflection lands the link at the target, then add the bias and map
        to raw (rad_to_raw is calibrated against the encoder angle)."""
        return true_to_encoder_raw(
            self._model, self._grav_data, self.jm, self.direction, qpos_true,
            self.qpos_bias, self.compliance)

    def boot(self) -> np.ndarray:
        """Begin an episode from the arm's current pose.

        The serial connection may stay open across episodes.  Every call
        resets all policy-facing control history and the wall-clock streaming
        schedule before enabling torque, so an interactive session has the
        same boot observation and first-tick behavior as a fresh process.
        Returns the boot qpos (rad).
        """
        raw0 = self.bus.read_all()
        qpos = self._encoder_to_true(raw0)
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
            self.bus.start_hold(raw0, SERVO_POSITION_KP, SERVO_POSITION_DEADZONE,
                                SERVO_TORQUE_LIMIT, SERVO_SPEED, SERVO_ACCEL)
        self.prev_raw_target = raw0.copy()
        self.ctrl_target = qpos.copy()
        self.profile.reset(qpos)
        self.qpos = qpos
        self.qvel = np.zeros(self.n_joints, dtype=np.float64)
        return qpos

    def controller_obs(self) -> np.ndarray:
        """Command/profile estimate in policy time, including under --slow."""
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
        final_raw = self._true_to_encoder_raw(rest_qpos)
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
                self._true_to_encoder_raw(target_qpos), max_delta)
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
        self.prev_raw_target = target_raw
        self.qpos = self._encoder_to_true(self.bus.read_all())

    def _write_raw(self, raw: np.ndarray) -> None:
        if self.execute:
            self.bus.write_all(raw, SERVO_SPEED, SERVO_ACCEL)

    def limited_target(self, previous_raw: np.ndarray, reference: np.ndarray,
                       action: np.ndarray) -> np.ndarray:
        """Shared policy and offline probe command shaping after action filtering."""
        target_qpos = action_to_target(reference, action, self.action_scale,
                                       self.xml_low, self.xml_high)
        return clamp_raw_delta(previous_raw, self._true_to_encoder_raw(target_qpos),
                               self.max_raw_delta)

    def scripted_target(self, previous_raw: np.ndarray, desired_raw: np.ndarray) -> np.ndarray:
        """Plan a scripted waypoint as a bounded action without touching the bus."""
        reference = self._encoder_to_true(previous_raw)
        desired = self._encoder_to_true(desired_raw)
        action = np.clip((desired - reference) / self.action_scale, -1.0, 1.0)
        return self.limited_target(previous_raw, reference, action)

    def tick(self, action: np.ndarray) -> np.ndarray:
        """Shape and execute one policy action; paces sub-target streaming to
        an absolute per-tick deadline (start-to-start period = wall tick),
        then reads the arm back into qpos/qvel. Returns the (clipped,
        EMA-smoothed) action actually applied — log this one."""
        action = np.clip(action.astype(np.float64), -1.0, 1.0)
        if self._action_ema is None:
            self._action_ema = action.copy()
        else:
            self._action_ema = self.ema_alpha * action + (1.0 - self.ema_alpha) * self._action_ema
        action = self._action_ema
        # Mirror sim: the (clipped, smoothed) action becomes the most recent
        # entry in the prev-actions buffer used for the NEXT obs.
        if self._prev_actions_n > 0:
            if self._prev_actions_n > 1:
                self.prev_actions[:-1] = self.prev_actions[1:]
            self.prev_actions[-1] = action.astype(np.float32)

        # Exactly matches training: raw-unit quantization + stiction deadzone.
        target_raw = self.limited_target(self.prev_raw_target, self.ctrl_target, action)
        limited_qpos = self._encoder_to_true(target_raw)
        self.profile.tick(self.ctrl_target, limited_qpos,
                          self.n_substeps, self._profile_dt)
        self.ctrl_target = limited_qpos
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
        stream_sub_targets(self.prev_raw_target, target_raw, n_interp,
                           window / n_interp, self._write_raw)
        self.last_stream_ms = (time.perf_counter() - t0) * 1e3
        self.last_window_ms = window * 1e3
        self._stream_deadline += self.wall_tick
        self.prev_raw_target = target_raw

        t0 = time.perf_counter()
        raw = self.bus.read_all()
        self.last_read_ms = (time.perf_counter() - t0) * 1e3
        new_qpos = self._encoder_to_true(raw)
        # Divide by the SIM tick, not the wall tick: under --slow the arm
        # covers the same per-tick delta in more wall time, and sim-time
        # velocities are what the policy saw in training.
        self.qvel = (new_qpos - self.qpos) / self.control_dt
        self.qpos = new_qpos
        return action
