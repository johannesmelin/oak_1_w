from __future__ import annotations

from dataclasses import dataclass
import threading


@dataclass(frozen=True)
class StateSnapshot:
    base_rpm: float
    running: bool
    quit_requested: bool
    current_speed_141: float
    current_speed_142: float
    line_found: bool
    medel_knopp: float | None
    raw_x: float | None
    goal_x: float | None
    error_px: float | None
    pixel_count: int
    frame_width: int
    frame_height: int
    average_count: int


class RuntimeState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._base_rpm = 0.0
        self._running = False
        self._quit_requested = False
        self._current_speed_141 = 0.0
        self._current_speed_142 = 0.0
        self._line_found = False
        self._medel_knopp: float | None = None
        self._raw_x: float | None = None
        self._goal_x: float | None = None
        self._error_px: float | None = None
        self._pixel_count = 0
        self._frame_width = 0
        self._frame_height = 0
        self._average_count = 0

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return StateSnapshot(
                base_rpm=self._base_rpm,
                running=self._running,
                quit_requested=self._quit_requested,
                current_speed_141=self._current_speed_141,
                current_speed_142=self._current_speed_142,
                line_found=self._line_found,
                medel_knopp=self._medel_knopp,
                raw_x=self._raw_x,
                goal_x=self._goal_x,
                error_px=self._error_px,
                pixel_count=self._pixel_count,
                frame_width=self._frame_width,
                frame_height=self._frame_height,
                average_count=self._average_count,
            )

    def set_speed_and_run(self, rpm: float) -> None:
        with self._lock:
            self._base_rpm = rpm
            self._running = True

    def start(self) -> float | None:
        with self._lock:
            if self._base_rpm == 0:
                return None
            self._running = True
            return self._base_rpm

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._current_speed_141 = 0.0
            self._current_speed_142 = 0.0

    def request_quit(self) -> None:
        with self._lock:
            self._quit_requested = True
            self._running = False
            self._current_speed_141 = 0.0
            self._current_speed_142 = 0.0

    def set_current_speeds(self, speed_141: float, speed_142: float) -> None:
        with self._lock:
            self._current_speed_141 = speed_141
            self._current_speed_142 = speed_142

    def set_detection(
        self,
        *,
        found: bool,
        medel_knopp: float | None,
        raw_x: float | None,
        goal_x: float | None,
        pixel_count: int,
        frame_width: int,
        frame_height: int,
        average_count: int,
    ) -> None:
        with self._lock:
            self._line_found = found
            self._medel_knopp = medel_knopp
            self._raw_x = raw_x
            self._goal_x = goal_x
            self._error_px = None if medel_knopp is None or goal_x is None else medel_knopp - goal_x
            self._pixel_count = pixel_count
            self._frame_width = frame_width
            self._frame_height = frame_height
            self._average_count = average_count
