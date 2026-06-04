#!/usr/bin/env python3
"""Tune HSV thresholds from an OAK-1 W browser livestream."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import depthai as dai
import numpy as np

try:
    from oak1w_common import open_oak1w
except ModuleNotFoundError:
    from scripts.oak1w_common import open_oak1w


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>OAK-1 W HSV Livestream</title>
  <style>
    html, body {
      margin: 0;
      min-height: 100%;
      background: #101417;
      color: #eef3f5;
      font-family: system-ui, sans-serif;
    }
    header {
      height: 44px;
      display: flex;
      align-items: center;
      padding: 0 14px;
      background: #192126;
      border-bottom: 1px solid #2b363d;
      font-size: 15px;
      font-weight: 650;
    }
    main {
      display: grid;
      grid-template-columns: minmax(270px, 330px) minmax(0, 1fr);
      min-height: calc(100vh - 45px);
    }
    aside {
      border-right: 1px solid #2b363d;
      padding: 14px;
      background: #151c20;
    }
    label {
      display: grid;
      grid-template-columns: 88px 1fr 42px;
      align-items: center;
      gap: 10px;
      margin: 11px 0;
      font-size: 14px;
    }
    input[type="range"] {
      width: 100%;
    }
    input[type="checkbox"] {
      justify-self: start;
      width: 18px;
      height: 18px;
    }
    button {
      width: 100%;
      height: 34px;
      margin-top: 12px;
      border: 1px solid #3b4a52;
      background: #223039;
      color: #eef3f5;
      font-weight: 650;
      cursor: pointer;
    }
    button:hover {
      background: #2b3c46;
    }
    #status {
      margin-top: 12px;
      min-height: 20px;
      color: #b8c8cf;
      font-size: 13px;
    }
    section {
      display: grid;
      place-items: center;
      overflow: hidden;
    }
    img {
      display: block;
      max-width: 100%;
      max-height: calc(100vh - 45px);
      object-fit: contain;
    }
    @media (max-width: 760px) {
      main {
        grid-template-columns: 1fr;
      }
      aside {
        border-right: 0;
        border-bottom: 1px solid #2b363d;
      }
      section img {
        max-height: none;
      }
    }
  </style>
</head>
<body>
  <header>OAK-1 W HSV Livestream</header>
  <main>
    <aside>
      <label>H low <input id="h_low" type="range" min="0" max="179"><span></span></label>
      <label>H high <input id="h_high" type="range" min="0" max="179"><span></span></label>
      <label>S low <input id="s_low" type="range" min="0" max="255"><span></span></label>
      <label>S high <input id="s_high" type="range" min="0" max="255"><span></span></label>
      <label>V low <input id="v_low" type="range" min="0" max="255"><span></span></label>
      <label>V high <input id="v_high" type="range" min="0" max="255"><span></span></label>
      <label>Wrap hue <input id="wrap_hue" type="checkbox"><span></span></label>
      <label>Open <input id="open_kernel" type="range" min="0" max="15"><span></span></label>
      <label>Close <input id="close_kernel" type="range" min="0" max="15"><span></span></label>
      <button id="save">Save HSV</button>
      <div id="status"></div>
    </aside>
    <section><img src="/stream" alt="OAK-1 W HSV stream"></section>
  </main>
  <script>
    const ids = [
      "h_low", "h_high", "s_low", "s_high", "v_low", "v_high",
      "wrap_hue", "open_kernel", "close_kernel"
    ];

    function values() {
      const data = {};
      for (const id of ids) {
        const el = document.getElementById(id);
        data[id] = el.type === "checkbox" ? el.checked : Number(el.value);
      }
      return data;
    }

    function renderValues() {
      for (const id of ids) {
        const el = document.getElementById(id);
        const span = el.parentElement.querySelector("span");
        span.textContent = el.type === "checkbox" ? (el.checked ? "on" : "off") : el.value;
      }
    }

    async function sendSettings() {
      renderValues();
      await fetch("/settings", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(values())
      });
    }

    async function loadSettings() {
      const response = await fetch("/settings");
      const data = await response.json();
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el.type === "checkbox") {
          el.checked = Boolean(data[id]);
        } else {
          el.value = data[id];
        }
      }
      renderValues();
    }

    for (const id of ids) {
      document.getElementById(id).addEventListener("input", sendSettings);
    }

    document.getElementById("save").addEventListener("click", async () => {
      const response = await fetch("/save", {method: "POST"});
      const data = await response.json();
      document.getElementById("status").textContent = data.message;
    });

    loadSettings();
  </script>
</body>
</html>
"""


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


class SharedState:
    def __init__(self, settings: HsvSettings, save_path: Path, jpeg_quality: int) -> None:
        self.settings = settings
        self.save_path = save_path
        self.jpeg_quality = jpeg_quality
        self.jpeg: bytes | None = None
        self.running = True
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def get_settings(self) -> HsvSettings:
        with self.lock:
            return self.settings

    def update_settings(self, payload: dict[str, object]) -> HsvSettings:
        with self.lock:
            self.settings = replace(
                self.settings,
                h_low=int(payload.get("h_low", self.settings.h_low)),
                h_high=int(payload.get("h_high", self.settings.h_high)),
                s_low=int(payload.get("s_low", self.settings.s_low)),
                s_high=int(payload.get("s_high", self.settings.s_high)),
                v_low=int(payload.get("v_low", self.settings.v_low)),
                v_high=int(payload.get("v_high", self.settings.v_high)),
                wrap_hue=bool(payload.get("wrap_hue", self.settings.wrap_hue)),
                open_kernel=int(payload.get("open_kernel", self.settings.open_kernel)),
                close_kernel=int(payload.get("close_kernel", self.settings.close_kernel)),
            )
            return self.settings

    def update_jpeg(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        with self.condition:
            self.jpeg = encoded.tobytes()
            self.condition.notify_all()

    def save(self) -> HsvSettings:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        settings = self.get_settings()
        payload = asdict(settings) | {"project": "oak_1_w"}
        self.save_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return settings

    def stop(self) -> None:
        with self.condition:
            self.running = False
            self.condition.notify_all()


def create_rgb_queue(
    pipeline: dai.Pipeline,
    width: int,
    height: int,
    fps: int,
) -> dai.MessageQueue:
    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    output = camera.requestOutput(
        size=(width, height),
        type=dai.ImgFrame.Type.BGR888p,
        fps=fps,
    )
    return output.createOutputQueue()


def settings_from_file(path: Path, fallback: HsvSettings) -> HsvSettings:
    if not path.exists():
        return fallback
    payload = json.loads(path.read_text(encoding="utf-8"))
    return HsvSettings(
        h_low=int(payload.get("h_low", fallback.h_low)),
        h_high=int(payload.get("h_high", fallback.h_high)),
        s_low=int(payload.get("s_low", fallback.s_low)),
        s_high=int(payload.get("s_high", fallback.s_high)),
        v_low=int(payload.get("v_low", fallback.v_low)),
        v_high=int(payload.get("v_high", fallback.v_high)),
        wrap_hue=bool(payload.get("wrap_hue", fallback.wrap_hue)),
        open_kernel=int(payload.get("open_kernel", fallback.open_kernel)),
        close_kernel=int(payload.get("close_kernel", fallback.close_kernel)),
    )


def settings_to_json(settings: HsvSettings) -> dict[str, object]:
    return asdict(settings)


def odd_kernel(value: int) -> int:
    if value <= 1:
        return 0
    return value if value % 2 == 1 else value + 1


def apply_hsv_filter(frame: np.ndarray, settings: HsvSettings) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = np.array([settings.h_low, settings.s_low, settings.v_low], dtype=np.uint8)
    high = np.array([settings.h_high, settings.s_high, settings.v_high], dtype=np.uint8)

    if settings.wrap_hue:
        high_a = np.array([179, settings.s_high, settings.v_high], dtype=np.uint8)
        low_b = np.array([0, settings.s_low, settings.v_low], dtype=np.uint8)
        mask = cv2.inRange(hsv, low, high_a) | cv2.inRange(hsv, low_b, high)
    else:
        mask = cv2.inRange(hsv, low, high)

    open_size = odd_kernel(settings.open_kernel)
    if open_size:
        kernel = np.ones((open_size, open_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    close_size = odd_kernel(settings.close_kernel)
    if close_size:
        kernel = np.ones((close_size, close_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    result = cv2.bitwise_and(frame, frame, mask=mask)
    return mask, result


def panel_label(frame: np.ndarray, text: str) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (15, 20, 24), -1)
    cv2.putText(
        output,
        text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def compose_view(frame: np.ndarray, mask: np.ndarray, result: np.ndarray, settings: HsvSettings) -> np.ndarray:
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_pixels = int(np.count_nonzero(mask))
    percent = 100.0 * mask_pixels / max(1, mask.size)
    original = panel_label(frame, "Camera")
    mask_view = panel_label(mask_bgr, f"Mask {mask_pixels} px ({percent:.1f}%)")
    result_view = panel_label(result, "Filtered result")
    view = np.hstack([original, mask_view, result_view])

    text = (
        f"low=({settings.h_low},{settings.s_low},{settings.v_low}) "
        f"high=({settings.h_high},{settings.s_high},{settings.v_high}) "
        f"wrap={int(settings.wrap_hue)} open={settings.open_kernel} close={settings.close_kernel}"
    )
    cv2.rectangle(view, (0, view.shape[0] - 30), (view.shape[1], view.shape[0]), (15, 20, 24), -1)
    cv2.putText(
        view,
        text,
        (10, view.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (238, 243, 245),
        1,
        cv2.LINE_AA,
    )
    return view


def make_handler(state: SharedState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(PAGE.encode("utf-8"))
                return

            if parsed.path == "/settings":
                body = json.dumps(settings_to_json(state.get_settings())).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while state.running:
                    with state.condition:
                        state.condition.wait(timeout=1.0)
                        jpeg = state.jpeg
                    if jpeg is None:
                        continue
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"

            if parsed.path == "/settings":
                payload = json.loads(body.decode("utf-8") or "{}")
                settings = state.update_settings(payload)
                response = json.dumps(settings_to_json(settings)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response)
                return

            if parsed.path == "/save":
                state.save()
                response = json.dumps({"message": f"Saved {state.save_path}"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response)
                return

            self.send_response(404)
            self.end_headers()

    return Handler


def terminal_commands(state: SharedState) -> None:
    print("Terminal commands: s + Enter saves, p + Enter prints, q + Enter quits.")
    while state.running:
        line = sys.stdin.readline()
        if not line:
            return
        command = line.strip().lower()
        if command == "s":
            settings = state.save()
            print(json.dumps(settings_to_json(settings), indent=2))
        elif command == "p":
            print(json.dumps(settings_to_json(state.get_settings()), indent=2))
        elif command == "q":
            state.stop()
            return
        elif command:
            print(f"Unknown command: {command}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Device MXID")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=8091)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--save", type=Path, default=Path("configs/oak1w_hsv_filter.json"))
    parser.add_argument("--load", type=Path, default=Path("configs/oak1w_hsv_filter.json"))
    parser.add_argument("--h-low", type=int, default=0)
    parser.add_argument("--h-high", type=int, default=179)
    parser.add_argument("--s-low", type=int, default=0)
    parser.add_argument("--s-high", type=int, default=255)
    parser.add_argument("--v-low", type=int, default=0)
    parser.add_argument("--v-high", type=int, default=255)
    parser.add_argument("--wrap-hue", action="store_true")
    parser.add_argument("--open-kernel", type=int, default=0)
    parser.add_argument("--close-kernel", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fallback = HsvSettings(
        h_low=args.h_low,
        h_high=args.h_high,
        s_low=args.s_low,
        s_high=args.s_high,
        v_low=args.v_low,
        v_high=args.v_high,
        wrap_hue=args.wrap_hue,
        open_kernel=args.open_kernel,
        close_kernel=args.close_kernel,
    )
    settings = settings_from_file(args.load, fallback)
    state = SharedState(settings, args.save, args.jpeg_quality)

    server = ThreadingHTTPServer((args.web_host, args.web_port), make_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    command_thread = threading.Thread(target=terminal_commands, args=(state,), daemon=True)
    command_thread.start()

    host = "127.0.0.1" if args.web_host in ("0.0.0.0", "") else args.web_host
    print(f"Open viewer: http://{host}:{args.web_port}")

    try:
        with open_oak1w(args.device) as pipeline:
            queue = create_rgb_queue(pipeline, args.width, args.height, args.fps)
            device = pipeline.getDefaultDevice()

            pipeline.start()
            print(f"Opened {device.getDeviceId()}")
            print(f"Product: {device.getProductName()}")
            while pipeline.isRunning() and state.running:
                frame = queue.get().getCvFrame()
                current = state.get_settings()
                mask, result = apply_hsv_filter(frame, current)
                state.update_jpeg(compose_view(frame, mask, result, current))
    finally:
        state.stop()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=1.0)
        time.sleep(0.05)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
