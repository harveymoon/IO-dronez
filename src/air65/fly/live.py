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


# ---- pre-flight checks ---------------------------------------------------------------------------

def preflight_checks(m: dict) -> list[dict]:
    """The GO gate. m: measurements from the runner. Every check must pass before GO is taken."""
    out = []

    def add(key, label, value, ok):
        out.append({"id": key, "label": label, "value": value, "ok": bool(ok)})

    if m["sim"]:
        add("link", "link", "simulator", True)
        add("battery", "battery", f"{m['v_bat']:.2f} V", m["v_bat"] >= 3.8)
    else:
        hz, lq = m.get("link_hz"), m.get("lq")
        add("link", "link", f"{hz:.0f} Hz" + (f", lq {lq}%" if lq is not None else ", no telemetry"),
            hz is not None and hz >= 90 and lq is not None and lq >= 70)
        add("battery", "battery", f"{m['v_bat']:.2f} V" if m.get("v_bat_seen") else "no reading",
            m.get("v_bat_seen") and m["v_bat"] >= 3.8)
    add("video", "video", f"{m['video_fps']:.0f} fps", m["video_fps"] >= 50)
    ms = m.get("det_ms")
    add("detector", "detector", f"{ms:.1f} ms" if ms is not None else "no frames", ms is not None and ms <= 12)
    add("gates", "gates in view", f"{m['corners']} corners", m["corners"] >= 4)
    since = m["since_fix"]
    add("fix", "position fix", (f"{since * 1000:.0f} ms ago, \u00b1{m['sigma'] * 100:.0f} cm" if since < 10 else "none yet"),
        since < 0.2 and m["sigma"] <= 0.10)
    add("pad", "on the pad", f"{m['pad_err'] * 100:.0f} cm off", m["pad_err"] <= 0.30)
    add("camera", "camera model", m["camera_note"], m["sim"] or m["camera_note"] == "calibrated")
    add("loop", "control loop", f"{m['overruns_recent']} late ticks in 2 s", m["overruns_recent"] == 0)
    return out


def project_gates(cam: CameraModel, corners: np.ndarray, p: np.ndarray, R: np.ndarray) -> list:
    """Each gate's 8 corners in the image from the estimated pose, or None when not all in front."""
    out = []
    for c in corners:
        pc = cam.world_to_cam(c, p, R)
        if (pc[:, 2] < 0.05).any():
            out.append(None)
            continue
        uv, _ = cam.project_cam(pc)
        out.append(np.round(uv, 1))
    return out


# ---- the runner ----------------------------------------------------------------------------------

def _keys() -> str:
    if os.name != "nt":
        return ""
    import msvcrt
    k = ""
    while msvcrt.kbhit():
        k += msvcrt.getwch()
    return k


def _yaw_from_quat(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _course_hello(course: Course) -> dict:
    gates = []
    for g in course.gates:
        c = course.corners_world(g)
        gates.append({"id": g.id, "position": list(g.position), "yaw_deg": g.yaw_deg,
                      "inner": np.round(c[:4], 3), "outer": np.round(c[4:], 3)})
    return {"name": course.name, "gates": gates, "start": course.start}


def run_live(course: Course, policy: str, detector: str, link, video: VideoSource, log=None,
             pcfg: PilotConfig | None = None, cam: CameraModel | None = None, max_s: float = 60.0,
             vbat_box: dict | None = None, verbose: bool = True, ecfg=None, time_scale: float = 1.0,
             wait_go: bool = False, truth_fn=None, camera_note: str = "", sim: bool = False,
             telemetry: bool = True) -> dict:
    """time_scale < 1 only with the slow-motion sim rig: pilot time = wall time x time_scale.
    wait_go: hold on the pad until GO (the UI, or the G key here) and every pre-flight check passes.
    truth_fn() -> (pos, quat) or None: the true pose (sim rig, mocap) for the UI and the log."""
    from ..vision.detector import Detector
    from ..ui.telemetry import CommandListener, Publisher
    cam = cam or CameraModel()
    det = Detector(detector)
    pilot = Pilot(course, policy, cam, cfg=pcfg, ecfg=ecfg)
    pilot.go = not wait_go
    corners = np.array([course.corners_world(g) for g in course.gates])
    pub = Publisher() if telemetry else None
    cmds = CommandListener() if telemetry else None
    q: queue.Queue = queue.Queue()
    t0 = now_ns()
    det_ms = deque(maxlen=600)
    frame_t = deque(maxlen=240)
    last_n = [0]
    det_log = log.stream("detections", ["t_arrival_s", "n", "ms", "dets"]) if log else None

    def on_frame(f):
        d = det(f.image)
        det_ms.append(det.last_ms)
        ta = (f.t_ns - t0) / 1e9 * time_scale
        frame_t.append(ta)
        last_n[0] = len(d)
        q.put((ta, d[:, :3], f.image))
        if det_log:
            det_log.row(round(ta, 4), len(d), round(det.last_ms, 2),
                        " ".join(f"{u:.1f},{v:.1f},{int(t)}" for u, v, t, _ in d))

    video.on_frame(on_frame)
    vbat_box = vbat_box if vbat_box is not None else {"v": 4.2}
    cols = ["t_s", "t_ns", "phase", "armed", "roll", "pitch", "yaw", "thr", "x", "y", "z", "vx", "vy", "vz",
            "sigma_m", "next_gate", "laps", "v_bat", "since_fix_s", "overruns"]
    if truth_fn:
        cols += ["true_x", "true_y", "true_z"]
    p_log = log.stream("pilot", cols) if log else None
    ticker = Ticker(100.0 * time_scale)
    t = 0.0
    pilot.start(0.0, vbat_box["v"])
    pad = np.array(course.start["position"], float)
    hello = {"course": _course_hello(course), "fence": pilot.fence, "ceiling_m": pilot.cfg.ceiling_m,
             "lost_s": pilot.cfg.lost_s, "laps_target": pilot.cfg.laps, "policy": policy, "detector": detector,
             "camera": cam.to_dict(), "camera_note": camera_note, "sim": sim, "time_scale": time_scale,
             "log_dir": str(log.dir) if log else "", "wait_go": wait_go}
    t_go = None if wait_go else 0.0
    killed = ""
    k = 0
    sent_hist: deque = deque(maxlen=200)          # (t, packets sent) for the link rate
    over_hist: deque = deque(maxlen=200)          # (t, overruns)
    checks: list[dict] = []
    truth = None
    try:
        while True:
            ticker.wait()
            k += 1
            t = (now_ns() - t0) / 1e9 * time_scale
            while True:
                try:
                    ta, d, img = q.get_nowait()
                except queue.Empty:
                    break
                res = pilot.frame(ta, d)
                if pub:
                    x = pilot.est.x
                    pub.frame(img, {"t": round(ta, 3), "dets": np.round(d, 1), "used": res.used,
                                    "matched": res.n_matched, "gates": project_gates(cam, corners, x.p, x.R),
                                    "next": pilot.gates.next})
            keys = _keys()
            if " " in keys or "\x1b" in keys:
                killed = "kill key"
                pilot._kill(t, killed)
            commands = cmds.poll() if cmds else []
            if wait_go and ("g" in keys.lower()):
                commands.append("go")
            for c in commands:
                if c == "kill":
                    pilot._kill(t, "kill (UI)")
                elif c == "abort":
                    pilot.abort(t)
                elif c == "go" and not pilot.go and pilot.phase == "ground":
                    bad = [x["label"] for x in checks if not x["ok"]]
                    if bad or not checks:
                        pilot.events.append((t, "go refused: " + (", ".join(bad) or "checks not run yet")))
                    else:
                        pilot.go, t_go = True, t
                        pilot.events.append((t, "go"))
            sticks, armed = pilot.tick(t, vbat_box["v"])
            link.set_sticks(*sticks)
            if armed and not link.armed:
                if not link.arm():
                    pilot._kill(t, "link refused to arm")
            elif not armed and link.armed:
                link.disarm("disarm: pilot")
            x = pilot.est.x
            if truth_fn and (p_log or (pub and k % 3 == 0)):
                truth = truth_fn()
            if p_log:
                row = [round(t, 3), t0 + int(t / time_scale * 1e9), pilot.phase, int(armed), *np.round(sticks, 3),
                       *np.round(x.p, 3), *np.round(x.v, 3), round(math.sqrt(max(np.trace(x.P[0:3, 0:3]), 0)), 3),
                       pilot.gates.next, len(pilot.lap_times), round(vbat_box["v"], 2), round(t - pilot.t_fix, 3),
                       ticker.overruns]
                if truth_fn:
                    row += list(np.round(truth[0], 3)) if truth is not None else ["", "", ""]
                p_log.row(*row)
            if pub and k % 3 == 0:
                st = getattr(link, "status", None)
                sent = getattr(st, "sent", None)
                sent_hist.append((t, sent))
                over_hist.append((t, ticker.overruns))
                link_hz = None
                if sent is not None and len(sent_hist) > 10:
                    (ta_, a_), (tb_, b_) = sent_hist[0], sent_hist[-1]
                    link_hz = (b_ - a_) / max(tb_ - ta_, 1e-3) / time_scale
                ls = getattr(st, "link", None)
                bat = getattr(st, "battery", None)
                o2 = [o for tt, o in over_hist if t - tt <= 2.0]
                fr = [f for f in frame_t if t - f <= 1.0]
                sig = math.sqrt(max(np.trace(x.P[0:3, 0:3]), 0.0))
                dm = float(np.median(list(det_ms)[-60:])) if det_ms else None
                m = {"sim": sim, "link_hz": link_hz, "lq": ls.up_lq if ls else None, "v_bat": vbat_box["v"],
                     "v_bat_seen": bat is not None, "video_fps": len(fr) / 1.0 if fr else 0.0, "det_ms": dm,
                     "corners": last_n[0], "since_fix": t - pilot.t_fix, "sigma": sig,
                     "pad_err": float(np.linalg.norm(x.p[:2] - pad[:2])), "camera_note": camera_note,
                     "overruns_recent": (o2[-1] - o2[0]) if o2 else 0}
                checks = preflight_checks(m)
                R = x.R
                state = {"t": round(t, 3), "phase": pilot.phase, "armed": bool(armed), "go": pilot.go,
                         "wait_go": wait_go, "reason": pilot.reason, "sticks": np.round(sticks, 3),
                         "p": np.round(x.p, 3), "v": np.round(x.v, 3), "speed": round(float(np.linalg.norm(x.v)), 2),
                         "yaw_deg": round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 1), "sigma": round(sig, 3),
                         "next_gate": pilot.gates.next, "gates_passed": pilot.gates.passed,
                         "laps": [round(v, 2) for v in pilot.lap_times], "laps_target": pilot.cfg.laps,
                         "v_bat": round(vbat_box["v"], 2), "since_fix": round(min(t - pilot.t_fix, 99.0), 3),
                         "overruns": ticker.overruns, "det_ms": None if dm is None else round(dm, 2),
                         "video_fps": round(m["video_fps"], 1), "link_hz": None if link_hz is None else round(link_hz, 1),
                         "lq": m["lq"], "corners": last_n[0], "checks": checks,
                         "ready": all(c["ok"] for c in checks), "t_go": t_go,
                         "events": [[round(a, 2), e] for a, e in pilot.events[-14:]],
                         "truth": None if truth is None else {
                             "p": np.round(truth[0], 3),
                             "yaw_deg": round(_yaw_from_quat(truth[1]), 1)}}
                pub.state(state)
                if k % 99 == 3:
                    pub.hello(hello)
            if pilot.phase == DONE and t - pilot.t_phase > 0.5:
                break
            if t_go is not None and t - t_go > max_s:
                pilot._kill(t, "time limit")
            if video.error:
                pilot._kill(t, f"video stopped: {video.error}")
    except KeyboardInterrupt:
        killed = "Ctrl+C"
        pilot._kill(t, killed)
    finally:
        link.disarm("disarm: end")
        if pub:
            pub.state({"t": round(t, 3), "phase": "done", "armed": False, "reason": pilot.reason, "final": True,
                       "laps": [round(v, 2) for v in pilot.lap_times],
                       "events": [[round(a, 2), e] for a, e in pilot.events[-14:]]})
            pub.close()
        if cmds:
            cmds.close()
    out = {"end": pilot.reason, "laps": [round(x, 2) for x in pilot.lap_times], "gates_counted": pilot.gates.passed,
           "loop_overruns": ticker.overruns, "detector_ms_median": round(float(np.median(det_ms)), 2) if det_ms else None,
           "detector_ms_p99": round(float(np.percentile(det_ms, 99)), 2) if det_ms else None,
           "events": [f"{t:6.2f}  {e}" for t, e in pilot.events]}
    if verbose:
        for e in out["events"]:
            print(e)
    return out
