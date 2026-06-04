from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CameraConfig:
    width: int = 1280
    height: int = 800
    fps: int = 5
    rotation: int = 180
    device: str | None = None
    hsv_config: Path = Path("configs/oak1w_hsv_filter.json")
    line_window: int = 5
    min_line_pixels: int = 20
    left_right_mask: float = 0.0
    top_mask: float = 0.0
    capture_interval_ms: int = 1000
    viewer_interval_ms: int = 1000
    viewer_scale: float = 0.5
    jpeg_quality: int = 70


@dataclass(frozen=True)
class ControlConfig:
    kp: float = 0.02
    ki: float = 0.0
    regulation_threshold_px: int = 20


@dataclass(frozen=True)
class MotorConfig:
    name: str
    motor_id: int
    reply_id: int
    direction: float


@dataclass(frozen=True)
class RobotConfig:
    can_backend: str = "slcan"
    can_interface: str = "/dev/ttyACM0"
    can_bitrate: int = 1000000
    can_tty_baudrate: int = 115200
    gear_ratio: float = 8.0
    # 1.0 is the verified drive direction for the mounted robot.
    drive_mount_sign: float = 1.0
    motors: tuple[MotorConfig, ...] = field(
        default_factory=lambda: (
            MotorConfig(name="Motor 1", motor_id=0x141, reply_id=0x241, direction=1.0),
            MotorConfig(name="Motor 2", motor_id=0x142, reply_id=0x242, direction=-1.0),
        )
    )


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
