"""Event-to-video delay measurement, shared by both latency tests.

Something visible is switched between two states, A and B, at random times (0.3-0.8 s apart, so
switching never locks to the 60 Hz frame rate):

- glass-to-glass: an LED (or a patch of screen) the drone camera looks at, on and off;
- stick-to-video: a stick step, seen in Betaflight's OSD stick overlay (drone disarmed, so it's safe).

Every frame's region of interest (ROI) is kept as a small grayscale crop. Afterwards, the
reference look of each state is the median of frames well inside that state; each switch is
matched to the first frame after it that looks more like the new state than the old one.
Delay = that frame's arrival time - the switch time. "Arrival" is when the frame reached this
process, so the number covers camera + transmitter + receiver + decode/capture.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SETTLE_NS = 150_000_000  # a frame this long after a switch is taken as fully in the new state
MAX_DELAY_NS = 400_000_000


@dataclass
class Recording:
    roi: tuple[int, int, int, int]                   # x, y, w, h in the source frame
    events: list[tuple[int, int]] = field(default_factory=list)          # (t_ns, new_state 0/1)
    frames: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (t_ns, gray crop)

    def add_frame(self, t_ns: int, image: np.ndarray) -> None:
        x, y, w, h = self.roi
        crop = image[y:y + h, x:x + w]
        if crop.ndim == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        self.frames.append((t_ns, crop.astype(np.float32)))


def random_gap_s(lo: float = 0.3, hi: float = 0.8) -> float:
    return random.uniform(lo, hi)


def _state_at(events: list[tuple[int, int]], t: int) -> tuple[int, int] | None:
    """(state, time since its switch) at time t, or None before the first event."""
    cur = None
    for te, s in events:
        if te > t:
            break
        cur = (s, t - te)
    return cur


def analyse(rec: Recording) -> dict:
    ev = sorted(rec.events)
    if len(ev) < 4 or not rec.frames:
        return {"ok": False, "why": "too few events or frames"}
    refs: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for t, crop in rec.frames:
        st = _state_at(ev, t)
        if st and st[1] > SETTLE_NS:
            nxt = next((te for te, _ in ev if te > t), None)
            if nxt is None or nxt - t > 20_000_000:  # not right before the next switch either
                refs[st[0]].append(crop)
    if not refs[0] or not refs[1]:
        return {"ok": False, "why": "no settled frames for one state"}
    ref = {s: np.median(np.stack(v), axis=0) for s, v in refs.items()}
    contrast = float(np.mean(np.abs(ref[1] - ref[0])))
    if contrast < 3.0:
        return {"ok": False, "why": f"states look the same in the ROI (contrast {contrast:.1f} gray levels)"}

    times = np.array([t for t, _ in rec.frames], dtype=np.int64)
    delays, misses = [], 0
    for te, s in ev:
        i = int(np.searchsorted(times, te, side="right"))
        hit = None
        while i < len(times) and times[i] - te < MAX_DELAY_NS:
            crop = rec.frames[i][1]
            if np.mean(np.abs(crop - ref[s])) < np.mean(np.abs(crop - ref[1 - s])):
                hit = times[i] - te
                break
            i += 1
        if hit is None:
            misses += 1
        else:
            delays.append(hit / 1e6)
    if not delays:
        return {"ok": False, "why": "no switch was seen in the video", "misses": misses}
    d = np.array(delays)
    gaps = np.diff(times) / 1e6
    return {
        "ok": True, "n": len(d), "misses": misses, "contrast": round(contrast, 1),
        "median_ms": round(float(np.median(d)), 1), "mean_ms": round(float(d.mean()), 1),
        "p10_ms": round(float(np.percentile(d, 10)), 1), "p90_ms": round(float(np.percentile(d, 90)), 1),
        "min_ms": round(float(d.min()), 1), "max_ms": round(float(d.max()), 1),
        "frame_interval_ms": round(float(np.median(gaps)), 2) if len(gaps) else None,
        "delays_ms": [round(x, 2) for x in delays],
    }


def save(rec: Recording, result: dict, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"roi": rec.roi, "events": rec.events, **result}, indent=2))
    lines = ["t_ns"] + [str(t) for t, _ in rec.frames]
    (folder / f"{name}_frames.csv").write_text("\n".join(lines))


def pick_roi(image: np.ndarray, title: str) -> tuple[int, int, int, int]:
    r = cv2.selectROI(title, image, showCrosshair=True)
    cv2.destroyWindow(title)
    if r[2] == 0 or r[3] == 0:
        raise SystemExit("no region selected")
    return tuple(int(v) for v in r)
