"""Telemetry between the flight process and the UI server, over UDP on localhost.

flight process -> UI (port STATE_PORT), fire and forget, never blocks the pilot:
    b"S" + json                       state, ~30 Hz
    b"H" + json                       hello: course, files, limits; once a second
    b"F" + u32 header length + json + jpeg     a video frame with its overlay, <= 30 fps
UI -> flight process (port CMD_PORT):
    json {"cmd": "go" | "abort" | "kill"}
"""

from __future__ import annotations

import json
import queue
import socket
import struct
import threading
import time

import cv2
import numpy as np

STATE_PORT = 47650
CMD_PORT = 47651
HOST = "127.0.0.1"
MAX_DATAGRAM = 65000
COMMANDS = ("go", "abort", "kill")


def _json(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), default=_default).encode()


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def encode_frame(header: dict, jpeg: bytes) -> bytes:
    h = _json(header)
    return b"F" + struct.pack("<I", len(h)) + h + jpeg


def decode(packet: bytes):
    """-> (kind, payload): ("state"|"hello", dict) or ("frame", (header dict, jpeg bytes))."""
    k = packet[:1]
    if k == b"S":
        return "state", json.loads(packet[1:])
    if k == b"H":
        return "hello", json.loads(packet[1:])
    if k == b"F":
        (n,) = struct.unpack("<I", packet[1:5])
        return "frame", (json.loads(packet[5:5 + n]), packet[5 + n:])
    raise ValueError(f"unknown packet {k!r}")


class Publisher:
    """In the flight process. state() and hello() send at once (a sendto on localhost is a few
    microseconds); frame() hands the image to a thread that scales and JPEG-encodes it."""

    def __init__(self, host: str = HOST, port: int = STATE_PORT, fps: float = 30.0, width: int = 480,
                 quality: int = 70) -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.min_dt = 1.0 / fps
        self.width, self.quality = width, quality
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._t_frame = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ui-publisher")
        self._thread.start()

    def _send(self, data: bytes) -> None:
        try:
            self.sock.sendto(data, self.addr)
        except OSError:
            pass                                    # nobody listening, buffer full: drop

    def state(self, s: dict) -> None:
        self._send(b"S" + _json(s))

    def hello(self, h: dict) -> None:
        self._send(b"H" + _json(h))

    def frame(self, image: np.ndarray, overlay: dict) -> None:
        now = time.perf_counter()
        if now - self._t_frame < self.min_dt:
            return
        self._t_frame = now
        try:
            self._q.put_nowait((image, overlay))
        except queue.Full:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                image, overlay = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            h, w = image.shape[:2]
            small = cv2.resize(image, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
            q = self.quality
            while True:
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
                data = encode_frame({**overlay, "w": w, "h": h}, jpg.tobytes())
                if len(data) <= MAX_DATAGRAM or q <= 30:
                    break
                q -= 15
            if len(data) <= MAX_DATAGRAM:
                self._send(data)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self.sock.close()


class CommandListener:
    """In the flight process: poll() returns the commands that arrived since the last call."""

    def __init__(self, host: str = HOST, port: int = CMD_PORT) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        try:
            self.sock.bind((host, port))
            self.ok = True
        except OSError:                             # another flight process holds the port
            self.ok = False

    def poll(self) -> list[str]:
        out = []
        if not self.ok:
            return out
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, OSError):
                return out
            try:
                cmd = json.loads(data).get("cmd")
            except (ValueError, AttributeError):
                continue
            if cmd in COMMANDS:
                out.append(cmd)

    def close(self) -> None:
        self.sock.close()


def send_command(cmd: str, host: str = HOST, port: int = CMD_PORT) -> None:
    if cmd not in COMMANDS:
        raise ValueError(cmd)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.sendto(_json({"cmd": cmd}), (host, port))
    finally:
        s.close()
