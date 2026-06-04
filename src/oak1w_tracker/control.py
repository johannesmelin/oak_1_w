from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time

from .config import ControlConfig


def reduce_speed_magnitude(speed: float, reduction: float) -> float:
    sign = 1.0 if speed >= 0 else -1.0
    new_abs = max(0.0, abs(speed) - reduction)
    return sign * new_abs


@dataclass
class LineFollower:
    config: ControlConfig
    integral_error: float = 0.0
    last_reg_time: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def reset(self) -> None:
        with self._lock:
            self.integral_error = 0.0
            self.last_reg_time = None

    def calculate(
        self,
        avg_x: float | None,
        goal_x: float,
        base_rpm: float,
        running: bool,
        now: float | None = None,
    ) -> tuple[float, float]:
        if not running or base_rpm == 0:
            return 0.0, 0.0

        speed_141 = base_rpm
        speed_142 = base_rpm

        with self._lock:
            if avg_x is None:
                self.integral_error = 0.0
                self.last_reg_time = None
                return 0.0, 0.0

            current_time = time.time() if now is None else now
            dt = 0.0 if self.last_reg_time is None else current_time - self.last_reg_time
            self.last_reg_time = current_time

            error = avg_x - goal_x
            if abs(error) <= self.config.regulation_threshold_px:
                self.integral_error = 0.0
                return speed_141, speed_142

            regulated_error = abs(error) - self.config.regulation_threshold_px
            self.integral_error += regulated_error * dt
            reduction = self.config.kp * regulated_error + self.config.ki * self.integral_error
            reduction = max(0.0, reduction)

            if error < 0:
                speed_141 = reduce_speed_magnitude(base_rpm, reduction)
            elif error > 0:
                speed_142 = reduce_speed_magnitude(base_rpm, reduction)

            return speed_141, speed_142
