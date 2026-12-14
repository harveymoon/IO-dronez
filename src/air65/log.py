"""One folder per flight under logs/: meta.json, CSV streams, and the video with a frame index.

Each CSV stream is written by one thread only (sticks by the sender, telemetry by the reader),
so no locks are needed. Video is encoded on its own thread from a bounded queue: if the encoder
falls behind, frames are dropped from the recording (counted), never from the live loop.
"""

from __future__ import annotations

import csv
import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from . import crsf
from .timing import now_ns


class CsvStream:
    def __init__(self, path: Path, header: list[str]) -> None:
        self.f = open(path, "w", newline="", buffering=1 << 16)
        self.w = csv.writer(self.f)
        self.w.writerow(header)

    def row(self, *values) -> None:
        self.w.writerow(values)

    def close(self) -> None:
        self.f.close()


class VideoRecorder:
    def __init__(self, folder: Path, fourcc: str = "MJPG", fps: float = 60.0, queue_size: int = 240) -> None:
        self.folder, self.fourcc, self.fps = folder, fourcc, fps
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.dropped = 0
        self.written = 0
        self.index = CsvStream(folder / "frames.csv", ["seq", "t_ns", "field", "file_frame"])
        self._writers: dict[tuple[int, int], cv2.VideoWriter] = {}
        self._thread = threading.Thread(target=self._run, name="video-recorder", daemon=True)
        self._thread.start()

    def __call__(self, frame) -> None:  # registered as a VideoSource on_frame callback
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _writer(self, h: int, w: int) -> cv2.VideoWriter:
        key = (h, w)
        if key not in self._writers:
            # a second size (e.g. fields vs whole frames) goes to its own file
            name = "video.avi" if not self._writers else f"video_{w}x{h}.avi"
            vw = cv2.VideoWriter(str(self.folder / name), cv2.VideoWriter_fourcc(*self.fourcc), self.fps, (w, h))
            if not vw.isOpened():
                raise RuntimeError(f"VideoWriter {self.fourcc} {w}x{h} did not open")
            self._writers[key] = vw
        return self._writers[key]

    def _run(self) -> None:
        counts: dict[tuple[int, int], int] = {}
        while True:
            f = self.q.get()
            if f is None:
                break
            h, w = f.image.shape[:2]
            self._writer(h, w).write(f.image)
            n = counts.get((h, w), 0)
            counts[(h, w)] = n + 1
            self.index.row(f.seq, f.t_ns, f.field, n)
            self.written += 1

    def close(self) -> None:
        self.q.put(None)
        self._thread.join(timeout=10)
        for vw in self._writers.values():
            vw.release()
        self.index.close()


class FlightLog:
    def __init__(self, root: str | os.PathLike = "logs", label: str = "", meta: dict | None = None) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.dir = Path(root) / (f"{stamp}_{label}" if label else stamp)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {"created": stamp, "label": label, "clock": "time.perf_counter_ns (QPC)",
                     "t0_ns": now_ns(), "t0_unix": time.time(), **(meta or {})}
        self._streams: list[CsvStream] = []
        self.video: VideoRecorder | None = None
        self._write_meta()

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))

    def stream(self, name: str, header: list[str]) -> CsvStream:
        s = CsvStream(self.dir / f"{name}.csv", header)
        self._streams.append(s)
        return s

    def record_video(self, source, fourcc: str = "MJPG", fps: float = 60.0) -> VideoRecorder:
        self.video = VideoRecorder(self.dir, fourcc, fps)
        source.on_frame(self.video)
        return self.video

    # ready-made hooks for ElrsLink ------------------------------------------------------------

    def link_hooks(self):
        sticks = self.stream("sticks", ["tick_ns", "sent_ns", "ch1", "ch2", "ch3", "ch4", "armed"])
        telem = self.stream("telemetry", ["t_ns", "type", "payload_hex", "decoded"])

        def on_sent(tick_ns, done_ns, chans, armed):
            sticks.row(tick_ns, done_ns, *(round(c, 1) for c in chans[:4]), int(armed))

        def on_telemetry(t_ns, ftype, payload, dec):
            if ftype in (crsf.TYPE_BATTERY, crsf.TYPE_LINK_STATS):
                telem.row(t_ns, hex(ftype), payload.hex(), json.dumps(dec.__dict__) if dec else "")

        return on_sent, on_telemetry

    def close(self, **summary) -> None:
        if self.video:
            self.video.close()
            summary.setdefault("video_frames_written", self.video.written)
            summary.setdefault("video_frames_dropped", self.video.dropped)
        for s in self._streams:
            s.close()
        self.meta["summary"] = summary
        self._write_meta()
