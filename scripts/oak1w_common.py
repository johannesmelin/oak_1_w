"""Shared helpers for the OAK-1 W line tracker lab."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import depthai as dai


@contextmanager
def open_oak1w(device_selector: str | None = None) -> Iterator[dai.Pipeline]:
    """Create a DepthAI v3 pipeline, optionally bound to a specific MXID."""
    device: dai.Device | None = None

    try:
        if device_selector:
            device = dai.Device(dai.DeviceInfo(device_selector))
            with dai.Pipeline(device) as pipeline:
                yield pipeline
        else:
            with dai.Pipeline() as pipeline:
                yield pipeline
    finally:
        if device is not None and not device.isClosed():
            device.close()
