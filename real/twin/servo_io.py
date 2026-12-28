"""Minimal native wrapper over scservo_sdk for the SO-101 servos.

Replaces vassar_feetech_servo_sdk.ServoController with only the methods
needed by the digital-twin tool. Fail-fast on any COMM error.
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from real.twin.constants import (
    SERVO_ACCEL, SERVO_POSITION_DEADZONE, SERVO_POSITION_KD, SERVO_POSITION_KI,
    SERVO_POSITION_KP, SERVO_SPEED, SERVO_TORQUE_LIMITS,
)

SDK_DIR = Path(__file__).resolve().parent.parent.parent.parent / "feetech-servo-sdk"
sys.path.insert(0, str(SDK_DIR))

import scservo_sdk as scs  # noqa: E402

ADDR_TORQUE_ENABLE = 40
ADDR_MAX_TORQUE = 16
ADDR_POSITION_KP = 21
ADDR_PROTECTION_CURRENT = 28
ADDR_OVERLOAD_TORQUE = 36
ADDR_MAX_ACCEL = 85
ADDR_CW_DEADZONE = 26
ADDR_CCW_DEADZONE = 27
ADDR_TORQUE_LIMIT = 48
ADDR_PRESENT_POSITION = 56
LEN_PRESENT_POSITION = 2
BAUDRATE = 1_000_000


class ServoBus:
    def __init__(self, port: str, servo_ids: list[int], allow_missing: bool = False):
        self.port = port
        self.servo_ids = list(servo_ids)
        self.allow_missing = allow_missing
        self.present_mask: np.ndarray = np.ones(len(self.servo_ids), dtype=bool)
        self.port_handler: scs.PortHandler | None = None
        self.packet_handler: scs.sms_sts | None = None
        self.sync_read: scs.GroupSyncRead | None = None
        # Last-known raw read per servo; missing slots stay at 2048 so the
        # viewer renders them at their mechanical midpoint.
        self._last_read: np.ndarray = np.full(len(self.servo_ids), 2048, dtype=np.int64)

    def connect(self) -> None:
        ph = scs.PortHandler(self.port)
        if not ph.openPort():
            raise RuntimeError(f"failed to open port {self.port}")
        if not ph.setBaudRate(BAUDRATE):
            ph.closePort()
            raise RuntimeError(f"failed to set baudrate {BAUDRATE} on {self.port}")
        self.port_handler = ph
        self.packet_handler = scs.sms_sts(ph)

        # Ping each servo to discover which are physically present. Without
        # --allow-missing this is just an early sanity check (one clear error
        # per missing ID instead of a cryptic sync-read failure later).
        present = np.zeros(len(self.servo_ids), dtype=bool)
        for i, sid in enumerate(self.servo_ids):
            _, result, _ = self.packet_handler.ping(sid)
            present[i] = (result == scs.COMM_SUCCESS)
        missing = [sid for sid, ok in zip(self.servo_ids, present) if not ok]
        if missing and not self.allow_missing:
            ph.closePort()
            self.port_handler = None
            self.packet_handler = None
            raise RuntimeError(
                f"servos not responding to ping: {missing}. "
                f"Re-run with --allow-missing to continue without them."
            )
        self.present_mask = present
        if missing:
            print(f"[ServoBus] allow_missing: skipping servos {missing}; "
                  f"active set = {[s for s, ok in zip(self.servo_ids, present) if ok]}")

        self.sync_read = scs.GroupSyncRead(
            self.packet_handler, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
        )
        for sid, ok in zip(self.servo_ids, self.present_mask):
            if not ok:
                continue
            if not self.sync_read.addParam(sid):
                raise RuntimeError(f"failed to add servo {sid} to sync read")

    def close(self, *, disable_torque: bool = False) -> None:
        """Disconnect only. Releasing a supported arm is an explicit operation."""
        if self.port_handler is None:
            return
        try:
            if disable_torque:
                self.disable_torque_all()
        finally:
            self.port_handler.closePort()
        self.port_handler = None
        self.packet_handler = None
        self.sync_read = None

    def read_registers(self, sid: int, address: int, size: int) -> list[int]:
        assert self.packet_handler is not None, "ServoBus not connected"
        data, result, error = self.packet_handler.readTxRx(sid, address, size)
        if result != scs.COMM_SUCCESS or error or len(data) != size:
            raise RuntimeError(
                f"servo {sid} read at {address} failed: comm={result}, "
                f"error={error}, received {len(data)}/{size} bytes")
        return data

    def write_checked(self, sid: int, address: int, data: list[int]) -> None:
        """A successful packet acknowledgement alone doesn't prove a setting took."""
        assert self.packet_handler is not None, "ServoBus not connected"
        result, error = self.packet_handler.writeTxRx(sid, address, len(data), data)
        if result != scs.COMM_SUCCESS or error:
            raise RuntimeError(f"servo {sid} write at {address} failed: comm={result}, error={error}")
        actual = self.read_registers(sid, address, len(data))
        if actual != data:
            raise RuntimeError(f"servo {sid} register {address} requested {data}, read {actual}")

    def start_calibrated_hold(self, raw: np.ndarray, *,
                              before_enable: Callable[[], None] | None = None) -> None:
        """Check the calibrated drive before entering policy or twin control."""
        if (len(self.servo_ids) != len(SERVO_POSITION_KP)
                or (not self.allow_missing and not self.present_mask.all())):
            raise RuntimeError("Calibrated control requires all six servos")
        for sid, present in zip(self.servo_ids, self.present_mask, strict=True):
            if not present:
                continue
            if self.read_registers(sid, scs.SMS_STS_LOCK, 1) != [1]:
                raise RuntimeError(f"servo {sid} EEPROM is unlocked")
            if self.read_registers(sid, scs.SMS_STS_MODE, 1) != [0]:
                raise RuntimeError(f"servo {sid} is not in position mode")
            if self.read_registers(sid, ADDR_POSITION_KP + 1, 2) != [SERVO_POSITION_KD, SERVO_POSITION_KI]:
                raise RuntimeError(f"servo {sid} D/I gains disagree with the calibrated drive")
        # A lower firmware ceiling silently clips SyncWritePosEx acceleration.
        # Match the checked, locked-bus setup used during identification.
        for sid, present in zip(self.servo_ids, self.present_mask, strict=True):
            if present and self.read_registers(sid, ADDR_MAX_ACCEL, 1) != [SERVO_ACCEL]:
                self.write_checked(sid, ADDR_MAX_ACCEL, [SERVO_ACCEL])
        self.start_hold(raw, SERVO_POSITION_KP, SERVO_POSITION_DEADZONE,
                        SERVO_TORQUE_LIMITS, SERVO_SPEED, SERVO_ACCEL,
                        before_enable=before_enable)

    def start_hold(self, raw: np.ndarray, kp, deadzone, limits: tuple[int, ...],
                   speed: int, accel: int,
                   should_stop: Callable[[], bool] | None = None, *,
                   before_enable: Callable[[], None] | None = None) -> None:
        """Stage a measured pose and verify settings before enabling torque.

        A sync write has no per-servo acknowledgement. A stale goal, ignored
        gain write or wrong operating mode must abort before torque-on.
        """
        for sid, present in zip(self.servo_ids, self.present_mask, strict=True):
            if present and self.read_registers(sid, scs.SMS_STS_MODE, 1) != [0]:
                raise RuntimeError(f"servo {sid} is not in position mode")
        self.set_position_kp(kp)
        self.set_position_deadzone(deadzone)
        self.set_torque_limit(limits)
        self.write_all(raw, speed, accel)
        for sid, goal, gain, dz, limit, present in zip(
                self.servo_ids, raw, kp, deadzone, limits, self.present_mask, strict=True):
            if not present:
                continue
            registers = self.read_registers(sid, ADDR_POSITION_KP, 7)
            if registers[0] != gain or registers[-2:] != [dz, dz]:
                raise RuntimeError(
                    f"servo {sid} gain/deadzone mismatch: read "
                    f"{registers[0]}/{registers[-2:]}, requested {gain}/{dz}")
            motion = self.read_registers(sid, scs.SMS_STS_ACC, 9)
            if (motion[0] != accel or int.from_bytes(motion[1:3], 'little') != goal
                    or int.from_bytes(motion[5:7], 'little') != speed
                    or int.from_bytes(motion[7:9], 'little') != limit):
                raise RuntimeError(f"servo {sid} motion register mismatch: {motion}")
        if should_stop is None or not should_stop():
            if before_enable is not None:
                before_enable()
            self.enable_torque_all()

    def _set_torque(self, value: int) -> None:
        assert self.packet_handler is not None, "ServoBus not connected"
        for sid, ok in zip(self.servo_ids, self.present_mask):
            if not ok:
                continue
            result, error = self.packet_handler.write1ByteTxRx(sid, ADDR_TORQUE_ENABLE, value)
            if result != scs.COMM_SUCCESS:
                raise RuntimeError(
                    f"servo {sid} torque write failed: "
                    f"{self.packet_handler.getTxRxResult(result)}"
                )
            if error != 0:
                raise RuntimeError(
                    f"servo {sid} torque write error: "
                    f"{self.packet_handler.getRxPacketError(error)}"
                )

    def enable_torque_all(self) -> None:
        self._set_torque(1)

    def disable_torque_all(self) -> None:
        self._set_torque(0)

    def set_position_kp(self, kp_per_servo) -> None:
        """Write position-loop proportional gain (addr 21) per servo (in
        servo_ids order). Factory default is 32; raising it makes the servo
        apply more torque per unit of position error, helping overcome static
        friction at small commanded deltas. Range 0..254 per value.
        Gravity-loaded joints (shoulder_lift, elbow_flex) need higher Kp; wrist
        joints oscillate at high Kp, so tune per joint."""
        assert self.packet_handler is not None, "ServoBus not connected"
        kp_list = list(kp_per_servo)
        assert len(kp_list) == len(self.servo_ids), (
            f"expected {len(self.servo_ids)} Kp values, got {len(kp_list)}"
        )
        for sid, kp, ok in zip(self.servo_ids, kp_list, self.present_mask):
            if not ok:
                continue
            assert 0 <= kp <= 254, f"servo {sid} kp out of range: {kp}"
            result, error = self.packet_handler.write1ByteTxRx(sid, ADDR_POSITION_KP, int(kp))
            if result != scs.COMM_SUCCESS:
                raise RuntimeError(
                    f"servo {sid} Kp write failed: "
                    f"{self.packet_handler.getTxRxResult(result)}"
                )
            if error != 0:
                raise RuntimeError(
                    f"servo {sid} Kp write error: "
                    f"{self.packet_handler.getRxPacketError(error)}"
                )

    def set_position_deadzone(self, deadzone_per_servo) -> None:
        """Write the symmetric position-correction deadzone (registers 26 / 27,
        CW / CCW) per servo. Units: 0.087°/unit, range 0..16, factory default 1.
        The servo's position loop will NOT try to correct when |error| is within
        ±deadzone, letting the joint settle anywhere inside a backlash gap
        without the PID hunting across it. Mitigates load-dependent chatter on
        gravity- or moment-loaded joints (shoulder_pan in particular).
        Registers are EEPROM and persist across power cycles, so this value
        outlives the running program until something else writes them."""
        assert self.packet_handler is not None, "ServoBus not connected"
        dz_list = list(deadzone_per_servo)
        assert len(dz_list) == len(self.servo_ids), (
            f"expected {len(self.servo_ids)} deadzone values, got {len(dz_list)}"
        )
        for sid, dz, ok in zip(self.servo_ids, dz_list, self.present_mask):
            if not ok:
                continue
            assert 0 <= dz <= 16, f"servo {sid} deadzone out of range: {dz}"
            for addr in (ADDR_CW_DEADZONE, ADDR_CCW_DEADZONE):
                result, error = self.packet_handler.write1ByteTxRx(sid, addr, int(dz))
                if result != scs.COMM_SUCCESS:
                    raise RuntimeError(
                        f"servo {sid} deadzone write (addr {addr}) failed: "
                        f"{self.packet_handler.getTxRxResult(result)}"
                    )
                if error != 0:
                    raise RuntimeError(
                        f"servo {sid} deadzone write (addr {addr}) error: "
                        f"{self.packet_handler.getRxPacketError(error)}"
                    )

    def set_torque_limit(self, limits: tuple[int, ...]) -> None:
        """Set each RAM torque cap in servo order, in thousandths of stall."""
        assert self.packet_handler is not None, "ServoBus not connected"
        if len(limits) != len(self.servo_ids) or not all(0 < limit <= 1000 for limit in limits):
            raise ValueError(f"Expected one torque limit in 1..1000 per servo, got {limits}")
        for sid, limit, ok in zip(self.servo_ids, limits, self.present_mask, strict=True):
            if not ok:
                continue
            result, error = self.packet_handler.write2ByteTxRx(
                sid, ADDR_TORQUE_LIMIT, int(limit))
            if result != scs.COMM_SUCCESS:
                raise RuntimeError(
                    f"servo {sid} torque-limit write failed: "
                    f"{self.packet_handler.getTxRxResult(result)}"
                )
            if error != 0:
                raise RuntimeError(
                    f"servo {sid} torque-limit write error: "
                    f"{self.packet_handler.getRxPacketError(error)}"
                )

    def read_pos_speed(self, servo_id: int) -> tuple[int, int]:
        """Read present position + present speed of ONE servo in a single bus
        transaction, and return the speed too — which the position-only read_all
        sync read does not. A single-servo round trip is a fraction of the full
        6-servo sync read (the latter measures ~1.4 ms at 1 Mbaud in the rollout
        loop), fast enough to sample one joint at several hundred Hz — enough to
        resolve mechanical resonances that alias at the 15 Hz control rate. Speed
        is the servo's reported signed raw value."""
        assert self.packet_handler is not None, "ServoBus not connected"
        pos, speed, result, error = self.packet_handler.ReadPosSpeed(servo_id)
        if result != scs.COMM_SUCCESS:
            raise RuntimeError(
                f"servo {servo_id} pos/speed read failed: "
                f"{self.packet_handler.getTxRxResult(result)}"
            )
        if error != 0:
            raise RuntimeError(
                f"servo {servo_id} pos/speed read error: "
                f"{self.packet_handler.getRxPacketError(error)}"
            )
        return pos, speed

    def read_all(self) -> np.ndarray:
        """Read present position for every connected servo. Returns int64 array
        in servo_ids order; entries for missing servos hold the placeholder
        2048 (mechanical midpoint) so downstream consumers don't need to know."""
        assert self.sync_read is not None and self.packet_handler is not None, "ServoBus not connected"
        if not self.present_mask.any():
            return self._last_read.copy()
        result = self.sync_read.txRxPacket()
        if result != scs.COMM_SUCCESS:
            raise RuntimeError(
                f"sync read failed: {self.packet_handler.getTxRxResult(result)}"
            )
        for i, (sid, ok) in enumerate(zip(self.servo_ids, self.present_mask)):
            if not ok:
                continue
            available, _ = self.sync_read.isAvailable(
                sid, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
            )
            if not available:
                raise RuntimeError(f"servo {sid} not available in sync read response")
            raw = self.sync_read.getData(sid, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
            self._last_read[i] = self.packet_handler.scs_tohost(raw, 15)
        return self._last_read.copy()

    def write_all(self, raw: np.ndarray, speed: int, accel: int) -> None:
        """Sync-write goal positions to every connected servo (in servo_ids
        order). Entries for missing servos are skipped."""
        assert self.packet_handler is not None, "ServoBus not connected"
        assert raw.shape == (len(self.servo_ids),), f"raw shape {raw.shape}"
        if not self.present_mask.any():
            return
        gsw = self.packet_handler.groupSyncWrite
        gsw.clearParam()
        for sid, pos, ok in zip(self.servo_ids, raw.tolist(), self.present_mask):
            if not ok:
                continue
            if not self.packet_handler.SyncWritePosEx(sid, int(pos), speed, accel):
                gsw.clearParam()
                raise RuntimeError(f"servo {sid} addParam failed in sync write")
        result = gsw.txPacket()
        gsw.clearParam()
        if result != scs.COMM_SUCCESS:
            raise RuntimeError(
                f"sync write failed: {self.packet_handler.getTxRxResult(result)}"
            )
