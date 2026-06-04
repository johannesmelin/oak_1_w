from __future__ import annotations


CMD_STOP = 0x81
CMD_SPEED_CLOSED_LOOP = 0xA2


def empty_command(command: int) -> bytes:
    return bytes([command, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])


def rpm_to_speed_control(output_rpm: float, gear_ratio: float) -> int:
    return int(round(output_rpm * gear_ratio * 600.0))


def build_speed_command(output_rpm: float, gear_ratio: float) -> bytes:
    speed_control = rpm_to_speed_control(output_rpm, gear_ratio)
    speed_bytes = speed_control.to_bytes(4, byteorder="little", signed=True)
    data = bytearray(empty_command(CMD_SPEED_CLOSED_LOOP))
    data[4:8] = speed_bytes
    return bytes(data)


def build_stop_command() -> bytes:
    return empty_command(CMD_STOP)

