"""Score the estimator against the simulator.

  python -m air65.estimator.simtest --policy runs/<run>/policy_best.pt --seconds 20

A policy flies the course in the simulator (one drone, with that episode's randomised delay,
thrust, mass and battery). Every 59.94 Hz video frame gets synthetic corner detections: the
true gate corners projected through the camera model, with pixel noise, missed corners, lost
frames and false detections, delivered `video_delay` late. The estimator sees only what the
real one will: the sticks sent, the battery voltage and those detections.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..course import Course
from ..sim.env import EnvConfig, RaceEnv
from ..sim.quad import quat_to_mat
from ..vision.corners import corner_types
from .camera import CameraModel
from .eskf import EstimatorConfig, GateEstimator

FRAME_DT = 1 / 59.94


@dataclass
class DetectorNoise:
    sigma_px: float = 1.5
    miss_prob: float = 0.15          # each visible corner
    lost_frame_prob: float = 0.10    # whole frame
    false_per_frame: float = 0.3     # mean false detections per frame
    wrong_type_prob: float = 0.03    # detector labels a corner with the wrong type
    with_types: bool = True          # detector reports corner types (one heatmap per type)
    video_delay_s: float = 0.035     # true glass-to-glass delay


def fly(policy_path: str | None, course: Course, seconds: float, seed: int, device: str = "cpu") -> dict:
    """Fly one episode; returns 100 Hz arrays of time, sticks, true pos/vel/quat/omega, battery."""
    torch.manual_seed(seed)
    cfg = EnvConfig(max_seconds=seconds + 1)
    env = RaceEnv(1, course, cfg=cfg, device=device, compile=False, seed=seed)
    ac = None
    if policy_path:
        from ..rl.ppo import ActorCritic
        ac = ActorCritic().to(device)
        ac.load_state_dict(torch.load(policy_path, map_location=device)["model"])
    rec = {k: [] for k in ("t", "sticks", "pos", "vel", "quat", "omega", "v_bat", "gates")}
    obs = env.obs()
    hover = env.sim.hover_throttle()

    def log(sticks):
        s = env.sim.s           # the sim swaps in a new state dict every step
        rec["sticks"].append(sticks)
        for k in ("pos", "vel", "quat", "omega"):
            rec[k].append(s[k][0].cpu().numpy().astype(np.float64))
        rec["v_bat"].append(float(s["v_bat"][0]))

    for i in range(int(seconds * 100)):
        if ac is not None:
            act = ac.act(obs, deterministic=True)
        else:  # scripted: gentle weave at hover throttle
            t = i / 100
            act = torch.tensor([[0.15 * math.sin(1.3 * t), 0.1 * math.sin(0.7 * t), 0.2 * math.sin(0.5 * t),
                                 2 * hover - 1]], device=device)
        a = act.clamp(-1, 1)[0].cpu().numpy().astype(np.float64)
        sticks = np.array([a[0], a[1], a[2], (a[3] + 1) / 2])
        rec["t"].append(i / 100)
        log(sticks)                       # state at t, sticks sent at t
        obs, rew, term, trunc, info = env.step(act)
        rec["gates"].append(int(info["passed"][0]))
        if bool(term[0] | trunc[0]):
            break
    out = {k: np.array(v) for k, v in rec.items()}
    s = env.sim.s
    out["sim"] = {"delay_ms": float(s["delay"][0]) / env.p.pid_hz * 1000, "thrust_scale": float(s["thrust_scale"][0]),
                  "mass": float(s["mass"][0])}
    return out


def interp_pose(tr: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Truth at time t: Hermite position, rotation stepped from the nearest sample by its rate."""
    ts = tr["t"]
    i = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
    h = ts[i + 1] - ts[i]
    u = (t - ts[i]) / h
    p0, p1, v0, v1 = tr["pos"][i], tr["pos"][i + 1], tr["vel"][i], tr["vel"][i + 1]
    pos = ((2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * h * v0
           + (-2 * u ** 3 + 3 * u ** 2) * p1 + (u ** 3 - u ** 2) * h * v1)
    j = i if u < 0.5 else i + 1
    R = quat_to_mat(torch.tensor(tr["quat"][j])).numpy()
    from .eskf import so3_exp
    R = R @ so3_exp(tr["omega"][j] * (t - ts[j]))
    return pos, R


def detections(cam: CameraModel, corners: np.ndarray, pos, R, noise: DetectorNoise, rng,
               per_gate: int = 8) -> np.ndarray:
    """(n, 3): pixel u, v and corner type (-1 when the detector gives none)."""
    if rng.random() < noise.lost_frame_prob:
        return np.zeros((0, 3))
    uv, vis = cam.project(corners, pos, R)
    cls = corner_types(uv.reshape(-1, 8, 2))[0].reshape(-1)[vis].astype(float)   # as the camera sees them
    uv = uv[vis]
    keep = rng.random(len(uv)) >= noise.miss_prob
    uv, cls = uv[keep] + rng.normal(0, noise.sigma_px, (int(keep.sum()), 2)), cls[keep]
    wrong = rng.random(len(cls)) < noise.wrong_type_prob
    cls[wrong] = rng.integers(0, per_gate, int(wrong.sum()))
    n_false = rng.poisson(noise.false_per_frame)
    fp = np.column_stack([rng.uniform(0, cam.width, n_false), rng.uniform(0, cam.height, n_false),
                          rng.integers(0, per_gate, n_false)])
    out = np.vstack([np.column_stack([uv, cls]), fp])
    if not noise.with_types:
        out[:, 2] = -1
    return out


class RenderedDetections:
    """Detections from the real detector on rendered frames: for each video frame the course is
    rendered from the true camera pose (fixed room textures, the camera model's own lens), analog
    artefacts are added, and the trained detector runs on the result."""

    def __init__(self, detector_path: str, course: Course, cam: CameraModel, seed: int = 0, thresh: float = 0.3,
                 strength: float = 1.0, batch: int = 32) -> None:
        from ..vision.artefacts import AnalogArtefacts
        from ..vision.detector import IN_H, IN_W, Detector, decode, preprocess
        from ..vision.render import Renderer
        self.det = Detector(detector_path, half=False, thresh=thresh)
        self.ren = Renderer(seed=seed)
        self.art = AnalogArtefacts(seed=seed, width=IN_W, height=IN_H, strength=strength)
        self.course, self.cam, self.batch = course, cam, batch
        self.size = (IN_W, IN_H)
        self._decode, self._pre = decode, preprocess
        tex, tile = self.ren._textures(1)
        self.tex = (tex, tile)
        self.K = {"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "k1": cam.k[0], "k2": cam.k[1]}
        self.ms_per_frame = 0.0

    @torch.no_grad()
    def __call__(self, poses: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
        import time as _t
        import torch.nn.functional as F
        from ..vision.render import course_scene
        out, det_s = [], 0.0
        for i in range(0, len(poses), self.batch):
            chunk = poses[i:i + self.batch]
            B = len(chunk)
            cam_pos = np.array([p + R @ self.cam.t_body_cam for p, R in chunk])
            R_wc = np.array([R @ self.cam.R_body_cam for _, R in chunk])
            sc = course_scene(self.course, cam_pos, R_wc)
            tex = (self.tex[0].expand(B, -1, -1, -1, -1), self.tex[1].expand(B, -1))
            r = self.ren.render(sc, K=self.ren.sample_intrinsics(B, fixed=self.K), textures=tex)
            img = self.art(F.interpolate(r["image"], size=self.size[::-1], mode="area"))
            torch.cuda.synchronize()
            t0 = _t.perf_counter()
            hm, off = self.det.net(self._pre(img))
            dets = self._decode(hm, off, (self.cam.width, self.cam.height), self.det.thresh)
            torch.cuda.synchronize()
            det_s += _t.perf_counter() - t0
            out += [d[:, :3] for d in dets]
        self.ms_per_frame = det_s / max(len(poses), 1) * 1000
        return out


def run(tr: dict, course: Course, cam: CameraModel, noise: DetectorNoise, ecfg: EstimatorConfig, seed: int,
        init_err_m: float = 0.03, rendered: RenderedDetections | None = None) -> dict:
    """rendered: take detections from the real detector on rendered frames instead of the
    synthetic noise model (noise.video_delay_s still sets the delay)."""
    rng = np.random.default_rng(seed)
    corners = np.array([course.corners_world(g) for g in course.gates])
    est = GateEstimator(corners, cam, cfg=ecfg)
    R0 = quat_to_mat(torch.tensor(tr["quat"][0])).numpy()
    est.init(0.0, tr["pos"][0] + rng.normal(0, init_err_m, 3), R0, tr["vel"][0],
             motor=est._collective(tr["sticks"][0][3], tr["v_bat"][0]))
    ts = tr["t"]
    frame_t = np.arange(0.0, ts[-1], FRAME_DT) + rng.uniform(0, FRAME_DT)
    pre = rendered([interp_pose(tr, tc) for tc in frame_t]) if rendered is not None else None
    fi = 0
    err_p, err_v, err_a, k_hist, seen = [], [], [], [], []
    used = total = 0
    for i, t in enumerate(ts):
        est.step(t, tr["sticks"][i], tr["v_bat"][i] + rng.normal(0, 0.02))
        # frames whose pictures have arrived by now
        while fi < len(frame_t) and frame_t[fi] + noise.video_delay_s <= t:
            tc = frame_t[fi]
            p_true, R_true = interp_pose(tr, tc)
            det = pre[fi] if pre is not None else detections(cam, corners.reshape(-1, 3), p_true, R_true, noise, rng)
            res = est.frame(tc + noise.video_delay_s, det)
            total += 1
            used += int(res.used)
            fi += 1
        x = est.x
        R_true = quat_to_mat(torch.tensor(tr["quat"][i])).numpy()
        err_p.append(np.linalg.norm(x.p - tr["pos"][i]))
        err_v.append(np.linalg.norm(x.v - tr["vel"][i]))
        dR = R_true.T @ x.R
        err_a.append(math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        k_hist.append(x.k)
        uv, vis = cam.project(corners.reshape(-1, 3), tr["pos"][i], R_true)
        seen.append(int(vis.sum()))
    ep, ev, ea = map(np.array, (err_p, err_v, err_a))
    return {
        "seconds": float(ts[-1]), "gates_passed": int(tr["gates"].sum()), "sim": tr["sim"],
        "frames": total, "frames_used": used, "fix_rate": round(used / max(total, 1), 3),
        "pos_err_m": {"rms": round(float(np.sqrt((ep ** 2).mean())), 3), "p95": round(float(np.percentile(ep, 95)), 3),
                      "max": round(float(ep.max()), 3)},
        "vel_err_ms": {"rms": round(float(np.sqrt((ev ** 2).mean())), 3), "max": round(float(ev.max()), 3)},
        "att_err_deg": {"rms": round(float(np.sqrt((ea ** 2).mean())), 2), "max": round(float(ea.max()), 2)},
        "thrust_scale_est_end": round(k_hist[-1], 3),
        "corners_in_view_mean": round(float(np.mean(seen)), 1),
        "series": {"pos_err": ep.tolist(), "corners_in_view": seen},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="policy checkpoint; without it a scripted weave is flown")
    ap.add_argument("--course", default="courses/oval-4.json")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detector", help="detector checkpoint: render every frame and use the real detector")
    ap.add_argument("--out", help="write the full result (with error series) to this JSON file")
    a = ap.parse_args(argv)
    course = Course.load(a.course)
    tr = fly(a.policy, course, a.seconds, a.seed)
    cam = CameraModel()
    rd = RenderedDetections(a.detector, course, cam, seed=a.seed) if a.detector else None
    res = run(tr, course, cam, DetectorNoise(), EstimatorConfig(), a.seed, rendered=rd)
    if rd is not None:
        res["detector_ms_per_frame_batched"] = round(rd.ms_per_frame, 2)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
    res.pop("series")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
