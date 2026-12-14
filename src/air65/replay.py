"""Replay a recorded flight through the detector and estimator, offline.

  air65 replay logs/<flight> --detector D.pt [--camera cameras/air65.json] [--video-out out.mp4]

Uses the sticks that were actually sent (sticks.csv, or the pilot log of an autonomous flight),
the battery telemetry, and the recorded video with each frame's arrival time (frames.csv). The
estimator starts at the course's start pose (the drone on the pad when recording began). Writes
<flight>/replay/estimate.csv and a summary; the optional video shows the detections (yellow
circles) and the gates projected from the estimate (red crosses), which should sit on each other.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .course import Course
from .estimator.camera import CameraModel
from .estimator.eskf import EstimatorConfig, GateEstimator


def _sticks_from_us(row: dict, order: str) -> np.ndarray:
    us = {c: float(row[f"ch{i + 1}"]) for i, c in enumerate(order)}
    return np.array([(us["A"] - 1500) / 500, (us["E"] - 1500) / 500, (us["R"] - 1500) / 500, (us["T"] - 1000) / 1000])


def load_flight(d: Path) -> dict:
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    order = meta.get("channel_order") or "AETR"
    sticks = []
    if (d / "sticks.csv").exists() and (d / "sticks.csv").stat().st_size > 60:
        for r in csv.DictReader(open(d / "sticks.csv")):
            sticks.append((int(r["sent_ns"]), _sticks_from_us(r, order), r["armed"] == "1"))
    elif (d / "pilot.csv").exists():
        for r in csv.DictReader(open(d / "pilot.csv")):
            if "t_ns" not in r:
                raise SystemExit("this pilot log has no t_ns column (recorded before replay existed)")
            sticks.append((int(r["t_ns"]), np.array([float(r[k]) for k in ("roll", "pitch", "yaw", "thr")]), r["armed"] == "1"))
    if not sticks:
        raise SystemExit(f"no sticks in {d}: replay needs sticks.csv (record with --port) or pilot.csv")
    vbat = []
    if (d / "telemetry.csv").exists():
        for r in csv.DictReader(open(d / "telemetry.csv")):
            if r["decoded"]:
                dec = json.loads(r["decoded"])
                if "volts" in dec and dec["volts"] > 2.5:
                    vbat.append((int(r["t_ns"]), float(dec["volts"])))
    if not vbat and (d / "pilot.csv").exists():
        vbat = [(int(r["t_ns"]), float(r["v_bat"])) for r in csv.DictReader(open(d / "pilot.csv")) if "t_ns" in r]
    frames = [(int(r["t_ns"]), int(r["file_frame"])) for r in csv.DictReader(open(d / "frames.csv")) if r["file_frame"] != ""]
    return {"meta": meta, "sticks": sticks, "vbat": vbat, "frames": frames, "video": d / "video.avi"}


def replay(d: Path, detector: str, course: Course, cam: CameraModel, ecfg: EstimatorConfig | None = None,
           video_out: str | None = None, verbose: bool = True) -> dict:
    from .vision.detector import Detector
    fl = load_flight(d)
    det = Detector(detector)
    est = GateEstimator(np.array([course.corners_world(g) for g in course.gates]), cam, cfg=ecfg)
    st = course.start
    yaw = math.radians(st.get("yaw_deg", 0.0))
    R0 = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    t0 = min(fl["sticks"][0][0], fl["frames"][0][0] if fl["frames"] else fl["sticks"][0][0])
    est.init(0.0, np.array(st["position"], float), R0, np.zeros(3), motor=0.0)
    events = [(t, 0, i) for i, (t, _, _) in enumerate(fl["sticks"])] + [(t, 1, i) for i, (t, _) in enumerate(fl["frames"])]
    events.sort()
    vb_t = np.array([t for t, _ in fl["vbat"]]) if fl["vbat"] else None
    cap = cv2.VideoCapture(str(fl["video"]))
    next_file = 0
    writer = None
    out_dir = d / "replay"
    out_dir.mkdir(exist_ok=True)
    ew = csv.writer(open(out_dir / "estimate.csv", "w", newline=""))
    ew.writerow(["t_s", "x", "y", "z", "vx", "vy", "vz", "roll_deg", "pitch_deg", "yaw_deg", "sigma_m", "since_fix_s"])
    n_frames = used = n_det = n_match = 0
    t_fix = -1e9
    for t_ns, kind, i in events:
        t = (t_ns - t0) / 1e9
        if kind == 0:
            _, sticks, armed = fl["sticks"][i]
            v = 4.0
            if vb_t is not None:
                j = int(np.clip(np.searchsorted(vb_t, t_ns) - 1, 0, len(vb_t) - 1))
                v = fl["vbat"][j][1]
            x = est.advance(t, v)
            est.record(t, sticks if armed else np.zeros(4))
            R = x.R
            ew.writerow([round(t, 3), *np.round(x.p, 3), *np.round(x.v, 3),
                         round(math.degrees(math.atan2(R[2, 1], R[2, 2])), 1),
                         round(math.degrees(-math.asin(np.clip(R[2, 0], -1, 1))), 1),
                         round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 1),
                         round(math.sqrt(max(np.trace(x.P[0:3, 0:3]), 0)), 3), round(t - t_fix, 3)])
        else:
            _, file_frame = fl["frames"][i]
            img = None
            while next_file <= file_frame:
                ok, img = cap.read()
                next_file += 1
                if not ok:
                    img = None
                    break
            if img is None:
                continue
            d_ = det(img)
            res = est.frame(t, d_[:, :3])
            n_frames += 1
            n_det += len(d_)
            n_match += res.n_matched
            if res.used:
                used += 1
                t_fix = t
            if video_out:
                im = img.copy()
                for u, v, _, _ in d_:
                    cv2.circle(im, (int(u), int(v)), 6, (0, 255, 255), 1, cv2.LINE_AA)
                uv, vis = cam.project(est.corners, est.x.p, est.x.R)
                for (u, v), ok in zip(uv, vis):
                    if ok:
                        cv2.drawMarker(im, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
                cv2.putText(im, f"t {t:6.2f}  matched {res.n_matched}/{len(d_)}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2, cv2.LINE_AA)
                if writer is None:
                    writer = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), 59.94, (im.shape[1], im.shape[0]))
                writer.write(im)
    if writer is not None:
        writer.release()
    out = {"frames": n_frames, "fix_rate": round(used / max(n_frames, 1), 3),
           "detections_per_frame": round(n_det / max(n_frames, 1), 1),
           "matched_per_frame": round(n_match / max(n_frames, 1), 1),
           "estimator": est.stats, "detector_ms_median": None}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    if verbose:
        print(json.dumps(out, indent=2))
    return out
