"""Fly the whole pilot against the simulator, in lockstep: the simulator plays the drone (with its
link delay, battery and randomised build) and the camera (the course rendered from the true pose
at 59.94 Hz, analog artefacts, the video delay), and the real detector, estimator, takeoff
controller and policy fly it from the pad.

  python -m air65.fly.simloop --policy runs/<run>/policy_best.pt --detector runs/<det>/detector.pt

Prints what happened (phases, laps, why it stopped) and how good the estimate was, and can save a
flight video with the estimate drawn on it.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from ..course import Course
from ..estimator.camera import CameraModel
from ..estimator.simtest import RenderedDetections, interp_pose
from ..sim.gates import GateTracker
from ..sim.params import DroneParams
from ..sim.quad import QuadSim, euler_to_quat, quat_to_mat
from .pilot import DONE, Pilot, PilotConfig

FRAME_DT = 1 / 59.94


def simulate(policy: str, detector: str, course: Course, seconds: float = 30.0, seed: int = 0,
             video_delay_s: float = 0.035, link_delay_ms: float = 25.0, thrust_scale: float = 1.0,
             mass_scale: float = 1.0, pcfg: PilotConfig | None = None, video_out: str | None = None,
             verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    params = DroneParams()
    cam = CameraModel()
    sim = QuadSim(1, params, device="cpu", control_hz=100, seed=seed)
    st = course.start
    yaw0 = math.radians(st.get("yaw_deg", 0.0))
    q0 = euler_to_quat(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(yaw0))
    sim.reset(pos=torch.tensor(st["position"], dtype=torch.float32), quat=q0, armed=False, spinning=False,
              delay_ms=link_delay_ms, thrust_scale=thrust_scale, mass_kg=params.mass_kg * mass_scale)
    truth_gates = GateTracker(course, 1, "cpu")
    truth_gates.reset()
    rd = RenderedDetections(detector, course, cam, seed=seed)
    pilot = Pilot(course, policy, cam, params, cfg=pcfg)
    pilot.start(0.0, float(sim.s["v_bat"][0]))

    hist = {k: [] for k in ("t", "pos", "vel", "quat", "omega")}
    rec = {k: [] for k in ("t", "pos", "est", "phase", "armed", "sticks", "sigma")}
    next_frame = rng.uniform(0, FRAME_DT)
    pending: list[tuple[float, float]] = []          # (capture time, arrival time)
    writer = None
    crashed_t = None
    t0 = time.perf_counter()
    n = int(seconds * 100)
    for i in range(n + 1):
        t = i / 100
        s = sim.s
        hist["t"].append(t)
        for k in ("pos", "vel", "quat", "omega"):
            hist[k].append(s[k][0].numpy().astype(np.float64))
        for k in hist:
            if len(hist[k]) > 60:
                hist[k].pop(0)
        # frames captured by now go into the pipeline; those that have arrived are detected
        while next_frame <= t:
            pending.append((next_frame, next_frame + video_delay_s))
            next_frame += FRAME_DT
        while pending and pending[0][1] <= t:
            tc, ta = pending.pop(0)
            tr = {k: np.array(v) for k, v in hist.items()}
            pose = interp_pose(tr, min(tc, tr["t"][-1]))
            det = rd([pose])[0]
            pilot.frame(ta, det)
            if video_out:
                writer = _draw(writer, video_out, rd, pose, pilot, det, cam)
        v_bat = float(s["v_bat"][0]) + rng.normal(0, 0.02)
        sticks, armed = pilot.tick(t, v_bat)
        rec["t"].append(t)
        rec["pos"].append(s["pos"][0].numpy().copy())
        rec["est"].append(pilot.est.x.p.copy())
        rec["phase"].append(pilot.phase)
        rec["armed"].append(armed)
        rec["sticks"].append(sticks.copy())
        rec["sigma"].append(math.sqrt(max(np.trace(pilot.est.x.P[0:3, 0:3]), 0)))
        if pilot.phase == DONE and t - pilot.t_phase > 0.3:
            break
        s["armed"][0] = armed
        prev = s["pos"].clone()
        sim.step(torch.as_tensor(sticks[None], dtype=torch.float32))
        truth_gates.update(prev, sim.s["pos"])
        if bool(sim.s["crashed"][0]) and crashed_t is None:
            crashed_t = t
            pilot.events.append((t, "CRASHED (truth)"))
            pilot._kill(t, "crashed")
    if writer is not None:
        writer.release()
    pos, est = np.array(rec["pos"]), np.array(rec["est"])
    ph = np.array(rec["phase"])
    err = np.linalg.norm(pos - est, axis=1)
    racing = ph == "race"
    airborne = np.isin(ph, ["takeoff", "race", "land"])
    out = {
        "seed": seed, "flight_s": round(rec["t"][-1], 2), "wall_s": round(time.perf_counter() - t0, 1),
        "end": pilot.reason or "time up", "crashed": crashed_t is not None,
        "height_at_disarm_m": round(float(-pos[[i for i, a in enumerate(rec["armed"]) if a][-1] if any(rec["armed"]) else -1][2]), 2),
        "speed_at_land_start": _speed_at(rec, "land"),
        "gates_true": int(truth_gates.passed[0]), "gates_counted": pilot.gates.passed,
        "laps": [round(x, 2) for x in pilot.lap_times],
        "est_err_m_airborne": {"rms": round(float(np.sqrt((err[airborne] ** 2).mean())), 3) if airborne.any() else None,
                               "max": round(float(err[airborne].max()), 3) if airborne.any() else None},
        "est_err_m_racing_rms": round(float(np.sqrt((err[racing] ** 2).mean())), 3) if racing.any() else None,
        "race_s": round(float(racing.sum()) / 100, 2),
        "events": [f"{t:6.2f}  {e}" for t, e in pilot.events],
        "detector_ms": round(rd.ms_per_frame, 2),
    }
    if verbose:
        print(json.dumps(out, indent=2))
    return out


def _speed_at(rec, phase):
    ph = rec["phase"]
    if phase not in ph:
        return None
    i = ph.index(phase)
    p = np.array(rec["pos"])
    return round(float(np.linalg.norm(p[min(i + 1, len(p) - 1)] - p[i]) * 100), 2)


def _draw(writer, path, rd, pose, pilot, det, cam):
    """One video frame: the rendered view with detections (circles) and the estimate's projected
    corners (crosses) and phase text."""
    import cv2
    import torch.nn.functional as F
    from ..vision.render import course_scene
    p, R = pose
    sc = course_scene(rd.course, (p + R @ cam.t_body_cam)[None], (R @ cam.R_body_cam)[None])
    tex = (rd.tex[0], rd.tex[1])
    r = rd.ren.render(sc, K=rd.ren.sample_intrinsics(1, fixed=rd.K), textures=tex)
    img = (r["image"][0].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8).copy()
    for u, v, ty in det:
        cv2.circle(img, (int(u), int(v)), 6, (0, 255, 255), 1, cv2.LINE_AA)
    uv, vis = cam.project(pilot.est.corners, pilot.est.x.p, pilot.est.x.R)
    for (u, v), ok in zip(uv, vis):
        if ok:
            cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
    txt = f"{pilot.phase}  gate {pilot.gates.next}  laps {len(pilot.lap_times)}"
    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if writer is None:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 59.94, (img.shape[1], img.shape[0]))
    writer.write(img)
    return writer


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--course", default="courses/oval-4.json")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", help="write a flight video (mp4) with detections and the estimate drawn on")
    a = ap.parse_args(argv)
    simulate(a.policy, a.detector, Course.load(a.course), a.seconds, a.seed, pcfg=PilotConfig(laps=a.laps),
             video_out=a.video)


if __name__ == "__main__":
    main()
