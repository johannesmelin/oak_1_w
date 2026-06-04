#!/usr/bin/env python3
"""Check that an OAK-1 W can be opened with DepthAI."""

from __future__ import annotations

import argparse

import depthai as dai

try:
    from oak1w_common import open_oak1w
except ModuleNotFoundError:
    from scripts.oak1w_common import open_oak1w


def print_discovered_devices() -> None:
    devices = dai.Device.getAllAvailableDevices()
    print(f"Discovered devices: {len(devices)}")
    for index, info in enumerate(devices, start=1):
        print(
            f"  {index}. name={info.name}, "
            f"state={info.state}, protocol={info.protocol}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Device MXID")
    args = parser.parse_args()

    print_discovered_devices()
    with open_oak1w(args.device) as pipeline:
        device = pipeline.getDefaultDevice()
        print("Opened device")
        print(f"MXID: {device.getDeviceId()}")
        print(f"Device name: {device.getDeviceName()}")
        print(f"Product name: {device.getProductName()}")

        cameras = device.getConnectedCameras()
        print("Connected cameras:")
        for socket in cameras:
            features = device.getCameraSensorNames().get(socket, "unknown")
            print(f"  - socket={socket}, sensor={features}")

        calibration = device.readCalibration()
        try:
            intrinsics = calibration.getCameraIntrinsics(
                dai.CameraBoardSocket.CAM_A,
                640,
                400,
                keepAspectRatio=True,
            )
            print("CAM_A intrinsics at 640x400:")
            for row in intrinsics:
                print("  " + " ".join(f"{value:9.3f}" for value in row))
        except Exception as exc:
            print(f"Could not read CAM_A intrinsics: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
