"""`air65 ui`: the flight dashboard, a small local web server (standard library only).

    GET  /                      the dashboard (static/)
    GET  /api/events            server-sent events: hello, state, frame (jpeg + overlay), status
    POST /api/cmd               {"cmd": "go" | "abort" | "kill"} -> the flight process
    GET  /api/flights           recorded flights in the logs folder, newest first
    GET  /api/flight?name=      one flight: pilot columns, detections, frame times, course
    GET  /api/frame?name=&i=    frame i of its video, as jpeg

Start it once and leave it open: it shows whichever `air65 fly` is running, and the logs between
flights. Bound to this PC only unless --host 0.0.0.0 (a tablet on the studio network).
"""

from __future__ import annotations

import base64
import csv
import json
import math
import mimetypes
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .telemetry import HOST, STATE_PORT, _default, decode, send_command

STATIC = Path(__file__).parent / "static"
MAX_POINTS = 4000


# ---- live data from the flight process -------------------------------------------------------------

class Live:
    """Latest hello / state / frame from the flight process, with a version number each."""

    def __init__(self, host: str = HOST, port: int = STATE_PORT) -> None:
        self.cond = threading.Condition()
        self.data = {"hello": None, "state": None, "frame": None}
        self.ver = {"hello": 0, "state": 0, "frame": 0}
        self.t_last = 0.0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        self.sock.bind((host, port))
        self.sock.settimeout(0.5)
        threading.Thread(target=self._run, daemon=True, name="ui-receiver").start()

    def _run(self) -> None:
        while True:
            try:
                pkt, _ = self.sock.recvfrom(70000)
            except socket.timeout:
                continue
            except OSError:
                continue
            try:
                kind, payload = decode(pkt)
            except (ValueError, KeyError):
                continue
            if kind == "frame":
                head, jpg = payload
                payload = json.dumps({**head, "jpeg": base64.b64encode(jpg).decode()})
            else:
                payload = json.dumps(payload)
            with self.cond:
                self.data[kind] = payload
                self.ver[kind] += 1
                self.t_last = time.monotonic()
                self.cond.notify_all()

    def age(self) -> float | None:
        return None if not self.t_last else time.monotonic() - self.t_last


# ---- recorded flights ------------------------------------------------------------------------------

def _read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _num(v: str):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def list_flights(root: Path) -> list[dict]:
    out = []
    if not root.exists():
        return out
    for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        mp = d / "meta.json"
        if not mp.exists():
            continue
        try:
            meta = json.loads(mp.read_text())
        except ValueError:
            continue
        s = meta.get("summary", {}) or {}
        out.append({"name": d.name, "label": meta.get("label", ""), "created": meta.get("created", ""),
                    "sim": bool(meta.get("sim")), "kind": "fly" if (d / "pilot.csv").exists() else "record",
                    "end": s.get("end"), "laps": s.get("laps") or [], "video": (d / "video.avi").exists(),
                    "notes": meta.get("notes", "")})
    return out


def _time_map(rows: list[dict]):
    """pilot.csv t_ns (QPC) -> t_s (pilot time, which runs slow under --time-scale)."""
    if len(rows) < 2:
        return None
    a, b = rows[0], rows[-1]
    ta, tb, na, nb = float(a["t_s"]), float(b["t_s"]), int(a["t_ns"]), int(b["t_ns"])
    k = (tb - ta) / max(nb - na, 1)
    return lambda n: ta + (n - na) * k


def _course(path: str) -> dict | None:
    from ..course import Course
    from ..fly.live import _course_hello
    try:
        return _course_hello(Course.load(path))
    except (OSError, ValueError, KeyError):
        return None


def load_flight(d: Path) -> dict:
    meta = json.loads((d / "meta.json").read_text())
    rows = _read_csv(d / "pilot.csv")
    step = max(1, math.ceil(len(rows) / MAX_POINTS))
    keep = rows[::step]
    cols = {}
    if keep:
        for k in keep[0].keys():
            if k in ("t_ns",):
                continue
            if k == "phase":
                cols[k] = [r[k] for r in keep]
            else:
                cols[k] = [_num(r[k]) for r in keep]
    phases, last = [], None
    for r in rows:
        if r["phase"] != last:
            phases.append([float(r["t_s"]), r["phase"]])
            last = r["phase"]
    tmap = _time_map(rows)
    frames = []
    if tmap:
        frames = [[round(tmap(int(r["t_ns"])), 4), int(r["file_frame"])]
                  for r in _read_csv(d / "frames.csv") if r.get("file_frame", "") not in ("", "-1")]
    dets = [[float(r["t_arrival_s"]), r["dets"]] for r in _read_csv(d / "detections.csv")]
    summary = meta.get("summary", {}) or {}
    events = summary.get("events") or [f"{t:6.2f}  {p}" for t, p in phases]
    return {"name": d.name, "meta": {k: v for k, v in meta.items() if k != "summary"}, "summary": summary,
            "cols": cols, "phases": phases, "events": events, "frames": frames, "dets": dets,
            "course": _course(meta.get("course", "")) if meta.get("course") else None}


class VideoCache:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.name = None
        self.cap = None
        self.pos = -1

    def jpeg(self, d: Path, i: int, width: int = 480) -> bytes | None:
        with self.lock:
            if self.name != d.name:
                if self.cap:
                    self.cap.release()
                self.cap = cv2.VideoCapture(str(d / "video.avi"))
                self.name, self.pos = d.name, -1
            if not self.cap.isOpened():
                return None
            if i != self.pos + 1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = self.cap.read()
            self.pos = i if ok else -1
        if not ok:
            return None
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


# ---- HTTP ------------------------------------------------------------------------------------------

def make_handler(live: Live, logs: Path, video: VideoCache):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):      # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=_default).encode(), "application/json")

        def _flight_dir(self, q: dict) -> Path | None:
            name = (q.get("name") or [""])[0]
            d = (logs / name).resolve()
            if not name or d.parent != logs.resolve() or not d.is_dir():
                return None
            return d

        def do_GET(self) -> None:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/api/events":
                return self._events()
            if u.path == "/api/flights":
                return self._json(list_flights(logs))
            if u.path == "/api/flight":
                d = self._flight_dir(q)
                return self._json(load_flight(d)) if d else self._json({"error": "no such flight"}, 404)
            if u.path == "/api/frame":
                d = self._flight_dir(q)
                try:
                    i = int((q.get("i") or ["0"])[0])
                except ValueError:
                    i = -1
                jpg = video.jpeg(d, i) if d and i >= 0 else None
                return self._send(200, jpg, "image/jpeg") if jpg else self._send(404, b"", "text/plain")
            rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
            f = (STATIC / rel).resolve()
            if f.parent != STATIC.resolve() or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if f.suffix == ".js":
                ctype = "text/javascript"
            self._send(200, f.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))

        def do_POST(self) -> None:
            u = urlparse(self.path)
            if u.path != "/api/cmd":
                return self._send(404, b"", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}").get("cmd")
                send_command(cmd)
            except (ValueError, AttributeError) as e:
                return self._json({"ok": False, "error": str(e)}, 400)
            self._json({"ok": True, "cmd": cmd})

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            seen = {"hello": 0, "state": 0, "frame": 0}
            t_status = 0.0
            try:
                while True:
                    with live.cond:
                        live.cond.wait(timeout=0.5)
                        fresh = [(k, live.data[k]) for k in seen if live.ver[k] != seen[k] and live.data[k]]
                        for k in seen:
                            seen[k] = live.ver[k]
                    out = b""
                    for k, payload in fresh:
                        out += f"event: {k}\ndata: {payload}\n\n".encode()
                    now = time.monotonic()
                    if now - t_status > 0.5:
                        t_status = now
                        age = live.age()
                        out += f"event: status\ndata: {json.dumps({'age': age})}\n\n".encode()
                    if out:
                        self.wfile.write(out)
                        self.wfile.flush()
            except (ConnectionError, OSError):
                return

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765, logs: str = "logs", open_browser: bool = True) -> None:
    from ..timing import set_console_title
    set_console_title(f"air65 ui :{port}")
    live = Live()
    srv = ThreadingHTTPServer((host, port), make_handler(live, Path(logs), VideoCache()))
    srv.daemon_threads = True
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    print(f"air65 ui on {url}   (Ctrl+C to stop)")
    if host == "0.0.0.0":
        print("open to the network: anyone on it can press GO, abort and kill")
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
