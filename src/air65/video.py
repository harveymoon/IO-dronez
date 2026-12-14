"""Video sources. Each runs a reader thread and stamps every frame with now_ns() on arrival.

- KepyurSource: kepyur's kp_live (Wi-Fi adapter as an SDR), raw frames read from its stdout.
- UvcSource:    an analog receiver into a USB capture device, through OpenCV (DirectShow).
- FileSource:   a recorded video replayed at its frame rate, for testing without hardware.

Consumers either poll `latest()` (the policy loop wants the newest frame and nothing else) or
register `on_frame` callbacks (the logger and latency tools want every frame).
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .timing import now_ns

NTSC_FIELD_NS = 16_683_350  # 1 / 59.94 Hz


@dataclass
class Frame:
    seq: int
    t_ns: int           # arrival time in this process (now_ns clock)
    image: np.ndarray   # BGR, uint8
    field: int = -1     # 0 = top, 1 = bottom when split from an interlaced frame; -1 = whole frame


class VideoSource:
    name = "video"

    def __init__(self) -> None:
        self._latest: Frame | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._callbacks = []
        self.seq = 0
        self.error: str | None = None

    def on_frame(self, fn) -> None:
        self._callbacks.append(fn)

    def latest(self) -> Frame | None:
        return self._latest

    def wait_next(self, after_seq: int = -1, timeout: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._latest is not None and self._latest.seq > after_seq
                                or self._stop.is_set(), timeout)
            f = self._latest
        return f if f is not None and f.seq > after_seq else None

    def _emit(self, image: np.ndarray, t_ns: int, field: int = -1) -> None:
        self.seq += 1
        f = Frame(self.seq, t_ns, image, field)
        with self._cond:
            self._latest = f
            self._cond.notify_all()
        for fn in self._callbacks:
            fn(f)

    def start(self) -> "VideoSource":
        self._thread = threading.Thread(target=self._run_guarded, name=f"video-{self.name}", daemon=True)
        self._thread.start()
        return self

    def _run_guarded(self) -> None:
        try:
            self._run()
        except Exception as e:  # surfaced to the caller through .error
            self.error = f"{type(e).__name__}: {e}"
        finally:
            with self._cond:
                self._cond.notify_all()

    def _run(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


class KepyurSource(VideoSource):
    """kp_live --frames writes each finished picture to stdout as rgb0 (4 bytes a pixel), no header.
    Analog NTSC is 720x484. Status JSON comes on stderr once a second; the latest is in .status.
    TODO(fork): a per-frame header (size, kepyur timestamp, lock) so sizes can change mid-stream."""

    name = "kepyur"

    def __init__(self, exe: str, mhz: float, width: int = 720, height: int = 484, extra_args=()) -> None:
        super().__init__()
        self.cmd = [exe, "--watch", str(mhz), "--kind", "analog", "--frames", *extra_args]
        self.width, self.height = width, height
        self.status: dict = {}
        self.proc: subprocess.Popen | None = None

    def _read_stderr(self) -> None:
        for line in self.proc.stderr:
            line = line.decode(errors="replace").strip()
            if line.startswith("{"):
                try:
                    self.status = json.loads(line)
                except json.JSONDecodeError:
                    pass

    def _run(self) -> None:
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        threading.Thread(target=self._read_stderr, name="kepyur-stderr", daemon=True).start()
        nbytes = self.width * self.height * 4
        out = self.proc.stdout
        while not self._stop.is_set():
            buf = bytearray(nbytes)
            view, got = memoryview(buf), 0
            while got < nbytes:
                n = out.readinto(view[got:])
                if not n:
                    raise RuntimeError(f"kp_live exited (code {self.proc.poll()})")
                got += n
            t = now_ns()
            rgb0 = np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 4)
            self._emit(np.ascontiguousarray(rgb0[:, :, 2::-1]), t)

    def stop(self) -> None:
        self._stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        super().stop()


class UvcSource(VideoSource):
    """USB capture device. Cheap analog grabbers deliver 30 interlaced frames a second; with
    split_fields each is emitted as two half-height fields (60 a second), the earlier one stamped
    one field period before arrival. Check which field comes first with a moving scene."""

    name = "uvc"

    def __init__(self, index: int = 0, width: int = 720, height: int = 480, fps: int = 60,
                 split_fields: bool = False, top_field_first: bool = True) -> None:
        super().__init__()
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.split_fields, self.top_first = split_fields, top_field_first
        self.actual: dict = {}

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(f"capture device {self.index} did not open")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.actual = {"width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                       "fps": cap.get(cv2.CAP_PROP_FPS)}
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                t = now_ns()
                if not ok:
                    raise RuntimeError("capture read failed")
                if self.split_fields:
                    first, second = (img[0::2], img[1::2]) if self.top_first else (img[1::2], img[0::2])
                    f0 = 0 if self.top_first else 1
                    self._emit(np.ascontiguousarray(first), t - NTSC_FIELD_NS, f0)
                    self._emit(np.ascontiguousarray(second), t, 1 - f0)
                else:
                    self._emit(img, t)
        finally:
            cap.release()


class FileSource(VideoSource):
    """Replays a video file at its own frame rate (or `fps`), looping if asked."""

    name = "file"

    def __init__(self, path: str, fps: float | None = None, loop: bool = False) -> None:
        super().__init__()
        self.path, self.fps, self.loop = path, fps, loop

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {self.path}")
        period = 1.0 / (self.fps or cap.get(cv2.CAP_PROP_FPS) or 60.0)
        nxt = time.perf_counter()
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    if not self.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                nxt += period
                delay = nxt - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                self._emit(img, now_ns())
        finally:
            cap.release()
