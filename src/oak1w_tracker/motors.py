from __future__ import annotations

import threading
import time
from typing import Any

from .config import MotorConfig, RobotConfig
from .motor_protocol import CMD_SPEED_CLOSED_LOOP, CMD_STOP, build_speed_command, build_stop_command


class MotorController:
    def __init__(self, bus: Any, config: RobotConfig) -> None:
        self.bus = bus
        self.config = config
        self._can_lock = threading.RLock()

    @classmethod
    def open(cls, config: RobotConfig) -> "MotorController":
        import can

        bus_options = {
            "interface": config.can_backend,
            "channel": config.can_interface,
            "bitrate": config.can_bitrate,
        }
        if config.can_backend == "slcan":
            bus_options["tty_baudrate"] = config.can_tty_baudrate
            bus_options["sleep_after_open"] = 0.2
        return cls(bus=can.interface.Bus(**bus_options), config=config)

    def _message(self, arbitration_id: int, data: bytes):
        import can

        return can.Message(arbitration_id=arbitration_id, data=data, is_extended_id=False)

    def send_and_wait_reply(
        self,
        msg: Any,
        motor: MotorConfig,
        expected_cmd: int | None = None,
        timeout_s: float = 0.05,
    ):
        import can

        with self._can_lock:
            try:
                self.bus.send(msg)
            except can.CanError as exc:
                print(f"[ERROR] CAN send failed for {motor.name}: {exc}")
                return None

            start = time.time()
            while time.time() - start < timeout_s:
                frame = self.bus.recv(timeout_s - (time.time() - start))
                if frame is None:
                    break
                if frame.arbitration_id == msg.arbitration_id and bytes(frame.data) == bytes(msg.data):
                    continue
                if frame.arbitration_id not in (motor.reply_id, motor.motor_id):
                    continue
                if expected_cmd is not None and len(frame.data) == 8 and frame.data[0] != expected_cmd:
                    continue
                return frame
            return None

    def send_motor_speed(self, motor: MotorConfig, physical_output_rpm: float) -> None:
        motor_rpm = physical_output_rpm * motor.direction * self.config.drive_mount_sign
        data = build_speed_command(motor_rpm, self.config.gear_ratio)
        msg = self._message(motor.motor_id, data)
        self.send_and_wait_reply(msg, motor, expected_cmd=CMD_SPEED_CLOSED_LOOP, timeout_s=0.05)

    def send_speeds(self, speed_141: float, speed_142: float) -> None:
        with self._can_lock:
            self.send_motor_speed(self.config.motors[0], speed_141)
            self.send_motor_speed(self.config.motors[1], speed_142)

    def stop_motor(self, motor: MotorConfig) -> None:
        msg = self._message(motor.motor_id, build_stop_command())
        self.send_and_wait_reply(msg, motor, expected_cmd=CMD_STOP, timeout_s=0.1)

    def stop_all(self) -> None:
        with self._can_lock:
            for motor in self.config.motors:
                self.stop_motor(motor)

    def shutdown(self) -> None:
        shutdown = getattr(self.bus, "shutdown", None)
        if shutdown is not None:
            shutdown()
