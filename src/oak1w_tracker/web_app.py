from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from .config import AppConfig, CameraConfig, ControlConfig, RobotConfig
from .control import LineFollower
from .motors import MotorController
from .oak_camera import LineDetection, Oak1WCamera
from .state import RuntimeState


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>OAK-1 W Linetracker</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Arial, Helvetica, sans-serif;
      background: #f4f6f8;
      color: #17202a;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; background: #f4f6f8; }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 18px 24px;
      background: #ffffff;
      border-bottom: 1px solid #d7dde3;
    }
    h1 {
      margin: 0;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(260px, 340px) minmax(0, 1fr);
      gap: 20px;
      padding: 20px 24px 24px;
    }
    .controls, .camera { min-width: 0; }
    .controls {
      display: grid;
      gap: 16px;
      align-content: start;
    }
    .field { display: grid; gap: 6px; }
    label, .status-label {
      font-size: 13px;
      font-weight: 700;
      color: #46515c;
    }
    input, select {
      width: 100%;
      min-height: 40px;
      border: 1px solid #aeb8c2;
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 16px;
      background: #ffffff;
      color: #17202a;
    }
    .buttons {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    button {
      min-height: 42px;
      border: 0;
      border-radius: 6px;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled { cursor: wait; opacity: 0.65; }
    #start { background: #167a4a; color: #ffffff; }
    #stop { background: #b3261e; color: #ffffff; }
    .status {
      min-height: 150px;
      padding: 12px;
      border: 1px solid #d7dde3;
      border-radius: 6px;
      background: #ffffff;
      font-size: 14px;
      line-height: 1.45;
      white-space: pre-line;
    }
    .camera img {
      display: block;
      width: 100%;
      height: auto;
      max-height: calc(100vh - 120px);
      object-fit: contain;
      background: #0f1419;
      border: 1px solid #d7dde3;
    }
    @media (max-width: 820px) {
      header { align-items: flex-start; flex-direction: column; }
      main { grid-template-columns: 1fr; padding: 16px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>OAK-1 W Linetracker</h1>
    <div id="connection">Connecting</div>
  </header>
  <main>
    <section class="controls">
      <div class="field">
        <label for="speed">Speed rpm</label>
        <input id="speed" type="number" min="0" step="0.1" value="5.0">
      </div>
      <div class="field">
        <label for="rows">Rows</label>
        <input id="rows" type="number" min="1" step="1" value="2">
      </div>
      <div class="field">
        <label for="direction">Direction</label>
        <select id="direction">
          <option value="right" selected>Right</option>
          <option value="left">Left</option>
        </select>
      </div>
      <div class="field">
        <label for="left_right_mask">left_right_mask</label>
        <input id="left_right_mask" type="range" min="0" max="45" step="1" value="0">
        <output id="left_right_mask_value" for="left_right_mask">0%</output>
      </div>
      <div class="field">
        <label for="top_mask">top_mask</label>
        <input id="top_mask" type="range" min="0" max="90" step="1" value="0">
        <output id="top_mask_value" for="top_mask">0%</output>
      </div>
      <div class="buttons">
        <button id="start" type="button">Start</button>
        <button id="stop" type="button">Stop</button>
      </div>
      <div>
        <div class="status-label">Status</div>
        <div id="status" class="status">Waiting</div>
      </div>
    </section>
    <section class="camera">
      <img id="camera" src="/camera.jpg" alt="Camera">
    </section>
  </main>
  <script>
    const speedInput = document.getElementById("speed");
    const rowsInput = document.getElementById("rows");
    const directionInput = document.getElementById("direction");
    const leftRightMaskInput = document.getElementById("left_right_mask");
    const leftRightMaskValue = document.getElementById("left_right_mask_value");
    const topMaskInput = document.getElementById("top_mask");
    const topMaskValue = document.getElementById("top_mask_value");
    const startButton = document.getElementById("start");
    const stopButton = document.getElementById("stop");
    const cameraImage = document.getElementById("camera");
    const statusBox = document.getElementById("status");
    const connection = document.getElementById("connection");

    function setBusy(isBusy) {
      startButton.disabled = isBusy;
      stopButton.disabled = isBusy;
    }

    function fmt(value, digits = 1) {
      return value === null || value === undefined ? "-" : Number(value).toFixed(digits);
    }

    function setLeftRightMaskUi(value) {
      const mask = Math.round(Number(value) || 0);
      leftRightMaskInput.value = mask;
      leftRightMaskValue.textContent = `${mask}%`;
    }

    function setTopMaskUi(value) {
      const mask = Math.round(Number(value) || 0);
      topMaskInput.value = mask;
      topMaskValue.textContent = `${mask}%`;
    }

    function renderStatus(data) {
      connection.textContent = data.running ? "Running" : "Stopped";
      if (document.activeElement !== leftRightMaskInput) {
        setLeftRightMaskUi(data.left_right_mask);
      }
      if (document.activeElement !== topMaskInput) {
        setTopMaskUi(data.top_mask);
      }
      statusBox.textContent =
        `base=${fmt(data.base_rpm)} rpm\\n` +
        `0x141=${fmt(data.current_speed_141)} rpm\\n` +
        `0x142=${fmt(data.current_speed_142)} rpm\\n` +
        `medel_knopp=${fmt(data.medel_knopp)} px\\n` +
        `goal=${fmt(data.goal_x)} px\\n` +
        `error=${fmt(data.error_px)} px\\n` +
        `line=${data.line_found ? "found" : "missing"} pixels=${data.pixel_count}\\n` +
        `avg_n=${data.average_count}/${data.line_window}\\n` +
        `left_right_mask=${fmt(data.left_right_mask, 0)}%\\n` +
        `top_mask=${fmt(data.top_mask, 0)}%\\n` +
        `image=${data.frame_width}x${data.frame_height}\\n` +
        `orientation=${data.motor_orientation}\\n` +
        `route=${data.route.target_rows} rows ${data.route.direction}`;
    }

    async function postJson(url, body) {
      const response = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Request failed");
      }
      return data;
    }

    async function refreshStatus() {
      try {
        const response = await fetch("/api/status", {cache: "no-store"});
        renderStatus(await response.json());
      } catch (error) {
        connection.textContent = "Offline";
        statusBox.textContent = error.message;
      }
    }

    function refreshCamera() {
      cameraImage.src = `/camera.jpg?t=${Date.now()}`;
    }

    let maskUpdateTimer = null;
    async function postMasks() {
      try {
        await postJson("/api/settings", {
          left_right_mask: Number(leftRightMaskInput.value),
          top_mask: Number(topMaskInput.value),
        });
        await refreshStatus();
      } catch (error) {
        statusBox.textContent = error.message;
      }
    }

    leftRightMaskInput.addEventListener("input", () => {
      setLeftRightMaskUi(leftRightMaskInput.value);
      clearTimeout(maskUpdateTimer);
      maskUpdateTimer = setTimeout(postMasks, 180);
    });

    topMaskInput.addEventListener("input", () => {
      setTopMaskUi(topMaskInput.value);
      clearTimeout(maskUpdateTimer);
      maskUpdateTimer = setTimeout(postMasks, 180);
    });

    startButton.addEventListener("click", async () => {
      setBusy(true);
      try {
        await postJson("/api/start", {
          speed: Number(speedInput.value),
          rows: Number(rowsInput.value),
          direction: directionInput.value,
        });
        await refreshStatus();
      } catch (error) {
        statusBox.textContent = error.message;
      } finally {
        setBusy(false);
      }
    });

    stopButton.addEventListener("click", async () => {
      setBusy(true);
      try {
        await postJson("/api/stop", {});
        await refreshStatus();
      } catch (error) {
        statusBox.textContent = error.message;
      } finally {
        setBusy(false);
      }
    });

    refreshStatus();
    setInterval(refreshStatus, 1000);
    setInterval(refreshCamera, 1000);
  </script>
</body>
</html>
"""


class RateLimiter:
    def __init__(self, interval_s: float) -> None:
        self.interval_s = max(0.0, interval_s)
        self.last_time = 0.0

    def ready(self) -> bool:
        if self.interval_s <= 0:
            return True
        now = time.monotonic()
        if now - self.last_time < self.interval_s:
            return False
        self.last_time = now
        return True


class Oak1WLineTracker:
    def __init__(self, config: AppConfig, no_motors: bool = False) -> None:
        self.config = config
        self.no_motors = no_motors
        self.state = RuntimeState()
        self.line_follower = LineFollower(config.control)
        self.camera = Oak1WCamera(config.camera)
        self.motors: MotorController | None = None
        self._shutdown = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_frame_time = 0.0
        self._closed = False
        self._target_rows = 2
        self._direction = "right"

    def open_hardware(self) -> None:
        self.camera.open()
        if not self.no_motors:
            self.motors = MotorController.open(self.config.robot)

    def start_capture_loop(self) -> None:
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

    def _capture_loop(self) -> None:
        last_capture_time = 0.0
        viewer_limiter = RateLimiter(self.config.camera.viewer_interval_ms / 1000.0)

        while not self._shutdown.is_set():
            now_ms = time.time() * 1000.0
            if now_ms - last_capture_time < self.config.camera.capture_interval_ms:
                time.sleep(0.02)
                continue

            try:
                detection = self.camera.capture_process()
                self._regulate(detection)
                visual = self._draw_runtime_status(detection.visual, detection)
                if viewer_limiter.ready():
                    self._store_visual(visual)
            except Exception as exc:
                print(f"[WEB] Capture loop error: {exc}")
                time.sleep(0.5)

            last_capture_time = now_ms

    def _regulate(self, detection: LineDetection) -> None:
        self.state.set_detection(
            found=detection.found,
            medel_knopp=detection.avg_x,
            raw_x=detection.raw_x,
            goal_x=detection.goal_x,
            pixel_count=detection.pixel_count,
            frame_width=detection.frame_width,
            frame_height=detection.frame_height,
            average_count=detection.average_count,
        )

        snapshot = self.state.snapshot()
        if not snapshot.running:
            return

        if not detection.found:
            self.line_follower.reset()
            self.state.stop()
            self._send_speeds(0.0, 0.0)
            print("Line lost. Motors stopped.")
            return

        speed_141, speed_142 = self.line_follower.calculate(
            detection.avg_x,
            detection.goal_x,
            snapshot.base_rpm,
            snapshot.running,
        )
        self._send_speeds(speed_141, speed_142)
        self.state.set_current_speeds(speed_141, speed_142)

    def _send_speeds(self, speed_141: float, speed_142: float) -> None:
        if self.no_motors or self.motors is None:
            self.state.set_current_speeds(speed_141, speed_142)
            return
        self.motors.send_speeds(speed_141, speed_142)

    def _draw_runtime_status(self, visual: np.ndarray, detection: LineDetection) -> np.ndarray:
        output = visual.copy()
        snapshot = self.state.snapshot()
        line1 = (
            f"running={snapshot.running} base={snapshot.base_rpm:.1f} rpm "
            f"0x141={snapshot.current_speed_141:.1f} "
            f"0x142={snapshot.current_speed_142:.1f}"
        )
        line2 = (
            f"goal=center={detection.goal_x:.1f}px "
            f"medel_knopp={detection.avg_x if detection.avg_x is not None else None} "
            f"error={detection.error_px if detection.error_px is not None else None} "
            f"avg_n={detection.average_count} "
            f"left_right_mask={detection.left_right_mask:.0f}% "
            f"top_mask={detection.top_mask:.0f}%"
        )
        cv2.putText(output, line1, (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(output, line2, (12, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        scale = self.config.camera.viewer_scale
        if scale < 0.999:
            width = max(1, int(round(output.shape[1] * scale)))
            height = max(1, int(round(output.shape[0] * scale)))
            output = cv2.resize(output, (width, height), interpolation=cv2.INTER_AREA)
        return output

    def _store_visual(self, visual: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg",
            visual,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.config.camera.jpeg_quality],
        )
        if not ok:
            print("[WEB] Could not encode camera frame as JPEG.")
            return
        with self._frame_lock:
            self._latest_jpeg = encoded.tobytes()
            self._latest_frame_time = time.time()

    def latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def start_at_speed(self, rpm: float, rows: int, direction: str) -> tuple[bool, str]:
        if rpm <= 0:
            return False, "Speed must be greater than 0"
        if rows < 1:
            return False, "Rows must be at least 1"
        if direction not in ("right", "left"):
            return False, "Direction must be right or left"

        self._target_rows = rows
        self._direction = direction
        self.line_follower.reset()
        self.state.set_speed_and_run(rpm)
        self._send_speeds(rpm, rpm)
        return True, f"Starting at {rpm:.2f} rpm"

    def stop_motion(self) -> str:
        self.state.stop()
        self.line_follower.reset()
        self._send_speeds(0.0, 0.0)
        return "Motors stopped"

    def set_left_right_mask(self, value: float) -> float:
        mask = self.camera.set_left_right_mask(value)
        self.line_follower.reset()
        return mask

    def set_top_mask(self, value: float) -> float:
        mask = self.camera.set_top_mask(value)
        self.line_follower.reset()
        return mask

    def status_payload(self) -> dict:
        snapshot = self.state.snapshot()
        frame_age_s = None
        with self._frame_lock:
            if self._latest_frame_time > 0:
                frame_age_s = time.time() - self._latest_frame_time

        return {
            "running": snapshot.running,
            "base_rpm": snapshot.base_rpm,
            "current_speed_141": snapshot.current_speed_141,
            "current_speed_142": snapshot.current_speed_142,
            "line_found": snapshot.line_found,
            "medel_knopp": snapshot.medel_knopp,
            "raw_x": snapshot.raw_x,
            "goal_x": snapshot.goal_x,
            "error_px": snapshot.error_px,
            "pixel_count": snapshot.pixel_count,
            "average_count": snapshot.average_count,
            "line_window": self.config.camera.line_window,
            "frame_width": snapshot.frame_width,
            "frame_height": snapshot.frame_height,
            "frame_age_s": frame_age_s,
            "left_right_mask": self.camera.left_right_mask(),
            "top_mask": self.camera.top_mask(),
            "no_motors": self.no_motors,
            "motor_orientation": self.motor_orientation_label(),
            "route": {
                "target_rows": self._target_rows,
                "completed_rows": 0,
                "direction": self._direction,
                "next_action": "line_follow",
            },
        }

    def motor_orientation_label(self) -> str:
        if self.config.robot.drive_mount_sign < 0:
            return "inverted"
        return "normal"

    def create_flask_app(self):
        from flask import Flask, Response, jsonify, request

        app = Flask(__name__)

        @app.get("/")
        def index():
            return Response(INDEX_HTML, mimetype="text/html")

        @app.get("/camera.jpg")
        def camera_jpg():
            frame = self.latest_jpeg()
            if frame is None:
                return Response("No camera frame yet", status=503)
            return Response(frame, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

        @app.get("/api/status")
        def status():
            return jsonify(self.status_payload())

        @app.post("/api/start")
        def start():
            payload = request.get_json(silent=True) or {}
            try:
                speed = float(payload.get("speed", 0))
                rows = int(payload.get("rows", self._target_rows))
            except (TypeError, ValueError):
                return jsonify({"error": "Invalid speed or row count"}), 400
            direction = str(payload.get("direction", self._direction))

            ok, message = self.start_at_speed(speed, rows, direction)
            if not ok:
                return jsonify({"error": message}), 400
            data = self.status_payload()
            data["message"] = message
            return jsonify(data)

        @app.post("/api/stop")
        def stop():
            message = self.stop_motion()
            data = self.status_payload()
            data["message"] = message
            return jsonify(data)

        @app.post("/api/settings")
        def settings():
            payload = request.get_json(silent=True) or {}
            if "left_right_mask" in payload:
                try:
                    self.set_left_right_mask(float(payload["left_right_mask"]))
                except (TypeError, ValueError):
                    return jsonify({"error": "Invalid left_right_mask"}), 400
            if "top_mask" in payload:
                try:
                    self.set_top_mask(float(payload["top_mask"]))
                except (TypeError, ValueError):
                    return jsonify({"error": "Invalid top_mask"}), 400

            data = self.status_payload()
            data["message"] = "Settings updated"
            return jsonify(data)

        return app

    def run(self, host: str, port: int) -> None:
        flask_app = self.create_flask_app()
        try:
            self.open_hardware()
            self.start_capture_loop()
            print(f"Web interface: http://{host}:{port}")
            flask_app.run(host=host, port=port, threaded=True, use_reloader=False)
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shutdown.set()
        self.state.request_quit()

        try:
            self._send_speeds(0.0, 0.0)
        except Exception:
            pass

        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)

        self.camera.close()

        if self.motors is not None:
            self.motors.shutdown()
            print("CAN bus closed.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the OAK-1 W linetracker web UI.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--device", help="OAK-1 W MXID")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument(
        "--camera-rotation",
        type=int,
        choices=(0, 180),
        default=180,
        help="Rotate the camera image before HSV processing and display.",
    )
    parser.add_argument("--hsv-config", type=Path, default=Path("configs/oak1w_hsv_filter.json"))
    parser.add_argument("--capture-interval-ms", type=int, default=1000)
    parser.add_argument("--viewer-interval-ms", type=int, default=1000)
    parser.add_argument("--viewer-scale", type=float, default=0.5)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    parser.add_argument("--line-window", type=int, default=5)
    parser.add_argument("--min-line-pixels", type=int, default=20)
    parser.add_argument(
        "--left-right-mask",
        type=float,
        default=0.0,
        help="Percent of total image width masked on both left and right sides.",
    )
    parser.add_argument(
        "--top-mask",
        type=float,
        default=0.0,
        help="Percent of total image height masked from the top down.",
    )
    parser.add_argument("--kp", type=float, default=0.02)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--threshold-px", type=int, default=20)
    parser.add_argument("--can-backend", default="slcan")
    parser.add_argument("--can-interface", default="/dev/ttyACM0")
    parser.add_argument(
        "--motor-orientation",
        choices=("inverted", "normal"),
        default="normal",
        help="Use normal for the verified mounted direction; inverted reverses both drive motors.",
    )
    parser.add_argument("--no-motors", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    base = AppConfig()
    return replace(
        base,
        camera=CameraConfig(
            width=args.width,
            height=args.height,
            fps=args.fps,
            rotation=args.camera_rotation,
            device=args.device,
            hsv_config=args.hsv_config,
            line_window=args.line_window,
            min_line_pixels=args.min_line_pixels,
            left_right_mask=args.left_right_mask,
            top_mask=args.top_mask,
            capture_interval_ms=args.capture_interval_ms,
            viewer_interval_ms=args.viewer_interval_ms,
            viewer_scale=args.viewer_scale,
            jpeg_quality=args.jpeg_quality,
        ),
        control=ControlConfig(
            kp=args.kp,
            ki=args.ki,
            regulation_threshold_px=args.threshold_px,
        ),
        robot=replace(
            base.robot,
            can_backend=args.can_backend,
            can_interface=args.can_interface,
            drive_mount_sign=-1.0 if args.motor_orientation == "inverted" else 1.0,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracker = Oak1WLineTracker(config_from_args(args), no_motors=args.no_motors)

    try:
        tracker.run(host=args.host, port=args.port)
    except ModuleNotFoundError as exc:
        missing_package = exc.name or "unknown"
        print(f"[ERROR] Missing Python dependency: {missing_package}")
        print("Install dependencies with: python -m pip install -r requirements.txt")
        return 1
    except OSError as exc:
        print(f"[ERROR] Cannot start OAK-1 W linetracker: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nKeyboard interrupt. Stopping OAK-1 W linetracker...")
        tracker.close()
        return 0

    return 0
