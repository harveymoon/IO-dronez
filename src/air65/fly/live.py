"""The live runner: the pilot in real time, against the real drone or a real-time simulator.

Threads:
  video     frames arrive (kepyur / UVC / file / the sim rig) and the detector runs on each one
            in the video thread; detections are queued with the frame's arrival time
  main      100 Hz: drain the queue into the pilot, take its sticks, hand them to the link
  link      sends the newest sticks at 100 Hz, reads telemetry (battery)

Real hardware:   air65 fly --port COM5 --video kepyur --policy ... --detector ...
Real-time sim:   air65 fly --sim --policy ... --detector ...    (no hardware: the sim rig in
                 fly/rigproc.py plays the drone and camera in their own processes at wall-clock speed)

Space, Esc or Ctrl+C disarms at once. Everything goes to logs/<stamp>_fly/.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
from collections import deque

import numpy as np
import torch

from ..course import Course
from ..estimator.camera import CameraModel
from ..timing import Ticker, now_ns, set_timer_resolution_1ms
from ..video import VideoSource
from .pilot import DONE, Pilot, PilotConfig


# ---- the runner ----------------------------------------------------------------------------------

def _kill_key() -> bool:
    if os.name != "nt":
        return False
    import msvcrt
    while msvcrt.kbhit():
        if msvcrt.getwch() in (" ", "\x1b"):
            return True
    return False


def run_live(course: Course, policy: str, detector: str, link, video: VideoSource, log=None,
             pcfg: PilotConfig | None = None, cam: CameraModel | None = None, max_s: float = 60.0,
             vbat_box: dict | None = None, verbose: bool = True, ecfg=None, time_scale: float = 1.0) -> dict:
    """time_scale < 1 only with the slow-motion sim rig: pilot time = wall time x time_scale."""
    from ..vision.detector import Detector
    cam = cam or CameraModel()
    det = Detector(detector)
    pilot = Pilot(course, policy, cam, cfg=pcfg, ecfg=ecfg)
    q: queue.Queue = queue.Queue()
    t0 = now_ns()
    det_ms = deque(maxlen=600)
    det_log = log.stream("detections", ["t_arrival_s", "n", "ms", "dets"]) if log else None

    def on_frame(f):
        d = det(f.image)
        det_ms.append(det.last_ms)
        ta = (f.t_ns - t0) / 1e9 * time_scale
        q.put((ta, d[:, :3]))
        if det_log:
            det_log.row(round(ta, 4), len(d), round(det.last_ms, 2),
                        " ".join(f"{u:.1f},{v:.1f},{int(t)}" for u, v, t, _ in d))

    video.on_frame(on_frame)
    vbat_box = vbat_box if vbat_box is not None else {"v": 4.2}
    p_log = log.stream("pilot", ["t_s", "t_ns", "phase", "armed", "roll", "pitch", "yaw", "thr", "x", "y", "z", "vx", "vy", "vz",
                                 "sigma_m", "next_gate", "laps", "v_bat", "since_fix_s", "overruns"]) if log else None
    ticker = Ticker(100.0 * time_scale)
    t = 0.0
    pilot.start(0.0, vbat_box["v"])
    killed = ""
    try:
        while True:
            ticker.wait()
            t = (now_ns() - t0) / 1e9 * time_scale
            while True:
                try:
                    ta, d = q.get_nowait()
                except queue.Empty:
                    break
                pilot.frame(ta, d)
            if _kill_key():
                killed = "kill key"
                pilot._kill(t, killed)
            sticks, armed = pilot.tick(t, vbat_box["v"])
            link.set_sticks(*sticks)
            if armed and not link.armed:
                if not link.arm():
                    pilot._kill(t, "link refused to arm")
            elif not armed and link.armed:
                link.disarm("disarm: pilot")
            if p_log:
                x = pilot.est.x
                p_log.row(round(t, 3), t0 + int(t / time_scale * 1e9), pilot.phase, int(armed), *np.round(sticks, 3), *np.round(x.p, 3), *np.round(x.v, 3),
                          round(math.sqrt(max(np.trace(x.P[0:3, 0:3]), 0)), 3), pilot.gates.next, len(pilot.lap_times),
                          round(vbat_box["v"], 2), round(t - pilot.t_fix, 3), ticker.overruns)
            if pilot.phase == DONE and t - pilot.t_phase > 0.5:
                break
            if t > max_s:
                pilot._kill(t, "time limit")
            if video.error:
                pilot._kill(t, f"video stopped: {video.error}")
    except KeyboardInterrupt:
        killed = "Ctrl+C"
        pilot._kill(t, killed)
    finally:
        link.disarm("disarm: end")
    out = {"end": pilot.reason, "laps": [round(x, 2) for x in pilot.lap_times], "gates_counted": pilot.gates.passed,
           "loop_overruns": ticker.overruns, "detector_ms_median": round(float(np.median(det_ms)), 2) if det_ms else None,
           "detector_ms_p99": round(float(np.percentile(det_ms, 99)), 2) if det_ms else None,
           "events": [f"{t:6.2f}  {e}" for t, e in pilot.events]}
    if verbose:
        for e in out["events"]:
            print(e)
    return out
