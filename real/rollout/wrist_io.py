"""Wrist samples and torque gates. Only Live opens devices or can send packets.

Replay RGB is pre-policy (before area2), HWC uint8 or float [0,1]. Every
row is an observation before the corresponding action. Raw encoders prime
ArmLoop and supply its feedback, even when replaying a separate delayed or
noisy q/qvel/target trace from simulation.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from real.calib.calibration import load_calibration, load_compliance
from real.rollout.frame_bus import CameraFeed
from real.rollout.rollout_common import ArmLoop, DEFAULT_CAL, INIT_RANGE_SLACK, REPO_ROOT
from real.twin import constants as servo
from real.twin.mapping import load_joint_maps
from src.control.units import SERVO_DEADZONE_RAW, SERVO_RAW_PER_REV
from src.sim.scene import wrist_arm

WIDTH, HEIGHT = 1920, 1080


def build_arm(cfg, bus):
    """Bind the controller to the nominal fit and the checkpoint's wrist payload."""
    model = wrist_arm(cfg.lift)
    jm = load_joint_maps(model, DEFAULT_CAL)
    lo, hi = jm.cal_min(), jm.cal_max()
    if not ((lo >= 0) & (lo < hi) & (hi < SERVO_RAW_PER_REV)).all():
        raise ValueError("Invalid follower calibration ranges")
    env = cfg.lift_env
    arm = ArmLoop(model, env.n_substeps, jm, bus, env.action_scale, 1,
                  False, 1., 1., servo.INTERP_HZ, load_calibration(), load_compliance())
    path = REPO_ROOT / "sysid_logs/sessions" / servo.DRIVE_SESSION / "settings.json"
    fit = json.loads(path.read_text())
    trial = fit["trial_settings"]
    if (arm.n_interp != servo.PACKETS_PER_TICK or arm.n_interp != arm.n_substeps
            or not math.isclose(arm.control_hz, servo.POLICY_HZ, rel_tol=1e-6)
            or fit["hz"] != servo.POLICY_HZ or arm.max_raw_delta != fit["raw_limit"]
            or fit["speed"] != servo.SERVO_SPEED or fit["accel"] != servo.SERVO_ACCEL
            or tuple(fit["position_kp"]) != servo.SERVO_POSITION_KP
            or trial["ki"] != servo.SERVO_POSITION_KI or trial["kd"] != servo.SERVO_POSITION_KD
            or (fit["torque_limit"],)*5 + (trial["gripper_torque"],) != servo.SERVO_TORQUE_LIMITS
            or trial != cfg.motion_trials.lerobot):
        raise ValueError("Servo profile or timing disagrees with nominal drive")
    if (not np.array_equal(arm.limiter.qpos_bias, fit["bias"])
            or not np.array_equal(arm.limiter.compliance, fit["compliance"])):
        raise ValueError("Encoder calibration disagrees with nominal drive")
    bus.jm = jm
    return arm


def check_raw(jm, raw):
    if (raw.shape != (6,) or raw.dtype.kind not in "iu"
            or not ((raw >= jm.cal_min()) & (raw <= jm.cal_max())).all()):
        raise ValueError(f"Raw position outside follower calibration: {raw}")


def check_pose(arm, q):
    if (q.shape != (6,) or not ((q >= arm.xml_low - INIT_RANGE_SLACK)
                                & (q <= arm.xml_high + INIT_RANGE_SLACK)).all()):
        raise ValueError(f"Pose outside calibrated joint limits: {q}")


def sensor_rgb(frame, size):
    if frame.shape == (HEIGHT, WIDTH, 3):
        x = (WIDTH-HEIGHT)//2
        frame = cv2.resize(frame[:, x:x+HEIGHT], (size, size), interpolation=cv2.INTER_AREA)
    if frame.shape != (size, size, 3):
        raise ValueError(f"Expected {size} square RGB or {WIDTH}x{HEIGHT}, got {frame.shape}")
    if frame.dtype == np.uint8:
        frame = frame.astype(np.float32)/255.
    elif frame.dtype.kind != "f" or not ((frame >= 0) & (frame <= 1)).all():
        raise ValueError("Expected uint8 RGB or unit float RGB")
    return torch.as_tensor(frame, dtype=torch.float32).unsqueeze(0)


@dataclass
class Sample:
    rgb: np.ndarray
    frame_age_ms: float
    encoder_age_ms: float
    dropped_frames: int
    measured_at: float | None = None

    def check(self, limits):
        # Include preprocessing/inference before authorizing a new command.
        elapsed = 0 if self.measured_at is None else 1000*(time.monotonic()-self.measured_at)
        if not 0 <= self.frame_age_ms + elapsed <= limits.frame_timeout_ms:
            raise TimeoutError("Stale wrist camera frame")
        if not 0 <= self.encoder_age_ms + elapsed <= limits.encoder_timeout_ms:
            raise TimeoutError("Stale encoder read")
        if abs(self.frame_age_ms-self.encoder_age_ms) > 1000/servo.POLICY_HZ:
            raise TimeoutError("Wrist and encoder samples more than one tick apart")
        if not 0 <= self.dropped_frames <= limits.max_drops:
            raise TimeoutError("Wrist camera dropped too many frames")


class Replay:
    """No device handles, writes or torque methods. The final read holds the last pose."""
    def __init__(self, path: Path | None, size, ticks):
        if path is None:
            self.trace = dict(rgb=np.zeros((ticks, size, size, 3), dtype=np.uint8),
                              raw=np.full((ticks, 6), SERVO_RAW_PER_REV//2))
        else:
            with np.load(path, allow_pickle=False) as data:
                self.trace = dict(data)
        if "rgb" not in self.trace or "raw" not in self.trace:
            raise ValueError("Expected synchronized wrist rgb and raw arrays")
        self.count = len(self.trace["rgb"])
        if not self.count or any(len(x) != self.count for x in self.trace.values()):
            raise ValueError("Replay requires equally long nonempty traces")
        self.index = 0

    def read_all(self):
        raw = self.trace["raw"][self.index]
        check_raw(self.jm, raw)
        self.index = min(self.index+1, self.count-1)
        return raw.astype(np.int64)

    def sample(self, i):
        data = self.trace
        drops = data["dropped_frames"][i] if "dropped_frames" in data else 0
        if int(drops) != drops:
            raise ValueError("Expected integer frame drops")
        return Sample(data["rgb"][i],
                      float(data["frame_age_ms"][i]) if "frame_age_ms" in data else 0.,
                      float(data["encoder_age_ms"][i]) if "encoder_age_ms" in data else 0.,
                      int(drops))

    def verify(self, i, row):
        for key in ("action", "done_prob", "motor", "raw_target", "packets"):
            if key not in self.trace:
                continue
            expected = self.trace[key][i]
            tolerance = 0 if key in ("raw_target", "packets") else 1e-5
            if (row[key] is None or np.shape(row[key]) != np.shape(expected)
                    or not np.allclose(row[key], expected, atol=tolerance, rtol=0)):
                raise ValueError(f"Replay {key} mismatch at tick {i+1}")


class Live:
    """ArmLoop bus with timed reads and a separate threaded HiWonder feed."""
    def __init__(self, limits, delay_ms):
        self.limits = limits
        self.feed = CameraFeed("wrist", capture_delay=delay_ms/1000)
        self.seq = 0
        self.capture = None

    def connect(self, stack, device, port, protection):
        from real.twin.servo_io import ServoBus

        self.bus = ServoBus(port, self.jm.servo_ids())
        stack.callback(self.bus.close)
        self.bus.connect()
        self.check_protection(protection)
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open wrist camera /dev/video{device}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        stack.callback(self.feed.stop)
        self.feed.start_capture(cap)

    def check_protection(self, protection):
        from real.twin.servo_io import (
            ADDR_MAX_TORQUE, ADDR_OVERLOAD_TORQUE, ADDR_PROTECTION_CURRENT, ADDR_TORQUE_ENABLE,
        )

        for sid, limit in zip(self.bus.servo_ids, servo.SERVO_TORQUE_LIMITS, strict=True):
            read = self.bus.read_registers
            if read(sid, ADDR_TORQUE_ENABLE, 1) != [0]:
                raise RuntimeError(f"Servo {sid} already powered. Support arm and release first.")
            ceiling = int.from_bytes(read(sid, ADDR_MAX_TORQUE, 2), "little")
            current = int.from_bytes(read(sid, ADDR_PROTECTION_CURRENT, 2), "little")
            overload, = read(sid, ADDR_OVERLOAD_TORQUE, 1)
            if (not limit <= ceiling <= 1000 or current != protection.protection_current
                    or overload != protection.overload_torque):
                raise RuntimeError(f"Servo {sid} protection mismatch: {ceiling=}, {current=}, {overload=}")

    def read_all(self):
        self.encoder_time = time.monotonic()
        raw = self.bus.read_all()
        if 1000*(time.monotonic()-self.encoder_time) > self.limits.encoder_timeout_ms:
            raise TimeoutError("Encoder read stalled")
        check_raw(self.jm, raw)
        return raw

    def write_all(self, raw, speed, accel):
        check_raw(self.jm, raw)
        self.bus.write_all(raw, speed, accel)

    def sample(self):
        seq, capture, bgr = self.feed.wait_next(self.seq, self.limits.frame_timeout_ms/1000)
        now = time.monotonic()
        if bgr.shape != (HEIGHT, WIDTH, 3) or bgr.dtype != np.uint8:
            raise ValueError(f"Expected {WIDTH}x{HEIGHT} uint8 wrist camera, got {bgr.shape}")
        if self.capture is not None and not 0 < 1000*(capture-self.capture) <= self.limits.frame_timeout_ms:
            raise TimeoutError("Wrist camera frame gap")
        drops = seq-self.seq-1 if self.seq else 0
        self.seq, self.capture = seq, capture
        return Sample(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 1000*(now-capture),
                      1000*(now-self.encoder_time), drops, now)

    def enable(self, arm):
        raw = arm.prev_raw_target

        def final_check():
            # Register staging takes time. Recheck the supported pose and
            # capture a fresh pair after readback, just before torque-on.
            measured = self.read_all()
            arm.qpos = arm.limiter.decode(measured)
            check_pose(arm, arm.qpos)
            if np.any(np.abs(measured-raw) > SERVO_DEADZONE_RAW):
                raise RuntimeError("Arm moved during preflight")
            self.sample().check(self.limits)
            # Torque-on writes can fail partway through the six motors.
            # From this point the finally block must attempt a fresh hold.
            arm.set_execute(True)

        self.bus.start_calibrated_hold(raw, before_enable=final_check)
