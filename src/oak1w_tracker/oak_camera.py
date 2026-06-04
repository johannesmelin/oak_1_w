from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import threading

import cv2
import depthai as dai
import numpy as np

from .config import CameraConfig


@dataclass(frozen=True)
class HsvSettings:
    h_low: int = 0
    h_high: int = 179
    s_low: int = 0
    s_high: int = 255
    v_low: int = 0
    v_high: int = 255
    wrap_hue: bool = False
    open_kernel: int = 0
    close_kernel: int = 0


@dataclass(frozen=True)
class LineDetection:
    visual: np.ndarray
    found: bool
    raw_x: float | None
    avg_x: float | None
    goal_x: float
    error_px: float | None
    pixel_count: int
    frame_width: int
    frame_height: int
    left_right_mask: float
    top_mask: float
    average_count: int


class MovingAverage:
    def __init__(self, window: int) -> None:
        self.values: deque[float] = deque(maxlen=max(1, window))

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if not self.values:
            return None
        return float(np.mean(self.values))

    def reset(self) -> None:
        self.values.clear()

    def count(self) -> int:
        return len(self.values)


def odd_kernel(value: int) -> int:
    if value <= 1:
        return 0
    return value if value % 2 == 1 else value + 1


def clamp_left_right_mask(value: float) -> float:
    return max(0.0, min(45.0, float(value)))


def clamp_top_mask(value: float) -> float:
    return max(0.0, min(90.0, float(value)))


def horizontal_mask_bounds(width: int, left_right_mask: float) -> tuple[int, int]:
    edge = int(round(width * clamp_left_right_mask(left_right_mask) / 100.0))
    edge = min(edge, max(0, (width - 1) // 2))
    return edge, width - edge


def vertical_mask_bounds(height: int, top_mask: float) -> tuple[int, int]:
    top = int(round(height * clamp_top_mask(top_mask) / 100.0))
    top = min(top, max(0, height - 1))
    return top, height


def load_hsv_settings(path: Path) -> HsvSettings:
    if not path.exists():
        return HsvSettings()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return HsvSettings(
        h_low=int(payload.get("h_low", 0)),
        h_high=int(payload.get("h_high", 179)),
        s_low=int(payload.get("s_low", 0)),
        s_high=int(payload.get("s_high", 255)),
        v_low=int(payload.get("v_low", 0)),
        v_high=int(payload.get("v_high", 255)),
        wrap_hue=bool(payload.get("wrap_hue", False)),
        open_kernel=int(payload.get("open_kernel", 0)),
        close_kernel=int(payload.get("close_kernel", 0)),
    )


def apply_hsv_filter(
    frame: np.ndarray,
    settings: HsvSettings,
    left_right_mask: float = 0.0,
    top_mask: float = 0.0,
) -> np.ndarray:
    left, right = horizontal_mask_bounds(frame.shape[1], left_right_mask)
    top, bottom = vertical_mask_bounds(frame.shape[0], top_mask)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if right <= left or bottom <= top:
        return mask

    roi = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    low = np.array([settings.h_low, settings.s_low, settings.v_low], dtype=np.uint8)
    high = np.array([settings.h_high, settings.s_high, settings.v_high], dtype=np.uint8)

    if settings.wrap_hue:
        high_a = np.array([179, settings.s_high, settings.v_high], dtype=np.uint8)
        low_b = np.array([0, settings.s_low, settings.v_low], dtype=np.uint8)
        roi_mask = cv2.inRange(hsv, low, high_a) | cv2.inRange(hsv, low_b, high)
    else:
        roi_mask = cv2.inRange(hsv, low, high)

    open_size = odd_kernel(settings.open_kernel)
    if open_size:
        kernel = np.ones((open_size, open_size), dtype=np.uint8)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)

    close_size = odd_kernel(settings.close_kernel)
    if close_size:
        kernel = np.ones((close_size, close_size), dtype=np.uint8)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)

    mask[top:bottom, left:right] = roi_mask
    return mask


def raw_x_from_mask(mask: np.ndarray, min_pixels: int) -> tuple[float | None, int]:
    xs = np.nonzero(mask)[1]
    if xs.size < min_pixels:
        return None, int(xs.size)
    return float(np.mean(xs)), int(xs.size)


def hide_masked_edges(frame: np.ndarray, left_right_mask: float, top_mask: float) -> np.ndarray:
    left, right = horizontal_mask_bounds(frame.shape[1], left_right_mask)
    top, bottom = vertical_mask_bounds(frame.shape[0], top_mask)
    if left <= 0 and right >= frame.shape[1] and top <= 0 and bottom >= frame.shape[0]:
        return frame

    visual = frame.copy()
    visual[:top, :] = (8, 12, 15)
    visual[:, :left] = (8, 12, 15)
    visual[:, right:] = (8, 12, 15)
    if top > 0:
        cv2.line(visual, (0, top), (visual.shape[1] - 1, top), (60, 70, 78), 1)
    cv2.line(visual, (left, 0), (left, visual.shape[0] - 1), (60, 70, 78), 1)
    cv2.line(visual, (right - 1, 0), (right - 1, visual.shape[0] - 1), (60, 70, 78), 1)
    return visual


def draw_detection(frame: np.ndarray, detection: LineDetection, settings: HsvSettings) -> np.ndarray:
    visual = frame.copy()
    goal_x = int(round(detection.goal_x))
    cv2.line(visual, (goal_x, 0), (goal_x, visual.shape[0] - 1), (0, 255, 0), 2)

    if detection.avg_x is not None:
        avg_x = int(round(detection.avg_x))
        cv2.line(visual, (avg_x, 0), (avg_x, visual.shape[0] - 1), (0, 0, 255), 2)

    if detection.found and detection.avg_x is not None:
        text = (
            f"medel_knopp={detection.avg_x:.1f} "
            f"goal={detection.goal_x:.1f} "
            f"error={detection.error_px:.1f}px "
            f"pixels={detection.pixel_count} "
            f"avg_n={detection.average_count}"
        )
    else:
        text = f"NO LINE  pixels={detection.pixel_count}"

    hsv_text = (
        f"HSV low=({settings.h_low},{settings.s_low},{settings.v_low}) "
        f"high=({settings.h_high},{settings.s_high},{settings.v_high}) "
        f"left_right_mask={detection.left_right_mask:.0f}% "
        f"top_mask={detection.top_mask:.0f}%"
    )

    cv2.rectangle(visual, (0, 0), (visual.shape[1], 62), (15, 20, 24), -1)
    cv2.putText(visual, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(visual, hsv_text, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (238, 243, 245), 1, cv2.LINE_AA)
    return visual


def rotate_frame(frame: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 0:
        return frame
    raise ValueError(f"Unsupported camera rotation: {rotation}")


class Oak1WCamera:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.settings = load_hsv_settings(config.hsv_config)
        self.average = MovingAverage(config.line_window)
        self._mask_lock = threading.Lock()
        self._left_right_mask = clamp_left_right_mask(config.left_right_mask)
        self._top_mask = clamp_top_mask(config.top_mask)
        self.device: dai.Device | None = None
        self.pipeline: dai.Pipeline | None = None
        self.queue: dai.MessageQueue | None = None

    def left_right_mask(self) -> float:
        with self._mask_lock:
            return self._left_right_mask

    def set_left_right_mask(self, value: float) -> float:
        new_value = clamp_left_right_mask(value)
        with self._mask_lock:
            if new_value != self._left_right_mask:
                self._left_right_mask = new_value
                self.average.reset()
            return self._left_right_mask

    def top_mask(self) -> float:
        with self._mask_lock:
            return self._top_mask

    def set_top_mask(self, value: float) -> float:
        new_value = clamp_top_mask(value)
        with self._mask_lock:
            if new_value != self._top_mask:
                self._top_mask = new_value
                self.average.reset()
            return self._top_mask

    def open(self) -> None:
        if self.config.device:
            self.device = dai.Device(dai.DeviceInfo(self.config.device))
            self.pipeline = dai.Pipeline(self.device)
        else:
            self.pipeline = dai.Pipeline()

        self.pipeline.__enter__()
        camera = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        output = camera.requestOutput(
            size=(self.config.width, self.config.height),
            type=dai.ImgFrame.Type.BGR888p,
            fps=self.config.fps,
        )
        try:
            self.queue = output.createOutputQueue(maxSize=1, blocking=False)
        except TypeError:
            self.queue = output.createOutputQueue()
        self.pipeline.start()

    def capture_process(self) -> LineDetection:
        if self.queue is None:
            raise RuntimeError("OAK-1 W camera is not open")

        frame = rotate_frame(self.queue.get().getCvFrame(), self.config.rotation)
        left_right_mask = self.left_right_mask()
        top_mask = self.top_mask()
        mask = apply_hsv_filter(frame, self.settings, left_right_mask, top_mask)
        raw_x, pixel_count = raw_x_from_mask(mask, self.config.min_line_pixels)
        if raw_x is None:
            self.average.reset()
            avg_x = None
        else:
            avg_x = self.average.update(raw_x)
        average_count = self.average.count()
        goal_x = (frame.shape[1] - 1) / 2.0
        error_px = None if avg_x is None else avg_x - goal_x
        found = avg_x is not None
        visual_frame = hide_masked_edges(frame, left_right_mask, top_mask)

        detection = LineDetection(
            visual=visual_frame,
            found=found,
            raw_x=raw_x,
            avg_x=avg_x,
            goal_x=goal_x,
            error_px=error_px,
            pixel_count=pixel_count,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            left_right_mask=left_right_mask,
            top_mask=top_mask,
            average_count=average_count,
        )
        return LineDetection(
            visual=draw_detection(visual_frame, detection, self.settings),
            found=found,
            raw_x=raw_x,
            avg_x=avg_x,
            goal_x=goal_x,
            error_px=error_px,
            pixel_count=pixel_count,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            left_right_mask=left_right_mask,
            top_mask=top_mask,
            average_count=average_count,
        )

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.__exit__(None, None, None)
            self.pipeline = None
        if self.device is not None and not self.device.isClosed():
            self.device.close()
            self.device = None
