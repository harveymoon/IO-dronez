"""State estimator: an error-state Kalman filter fed by the sticks sent and gate-corner detections.

Predict (100 Hz): a reduced Air65 model driven by the sticks the PC actually sent (delayed by the
link + flight-controller delay): body rates follow Betaflight's rate curve through a lag, thrust
follows throttle through the motor curve and battery voltage, plus drag. A thrust scale is
estimated as it flies.

Correct (each video frame): the known gate corners are projected from the predicted pose;
each detection is matched to the nearest predicted corner if it lies within a few sigma; the
matched corners update position, velocity (through the correlations), attitude and thrust scale
by their reprojection error. This works with one gate corner or many, no PnP needed.

Delay: a frame shows the drone as it was `video_delay` ago. The filter keeps a short history of
states and inputs; a frame's correction is applied at its capture time and the filter is then
re-run forward to now.

Error state (10): dp (3, world), dv (3, world), dtheta (3, body), dk (thrust scale).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..sim.params import DroneParams
from ..vision.corners import corner_types
from .camera import CameraModel


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3) + skew(w)
    k = w / th
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


@dataclass
class EstimatorConfig:
    stick_delay_s: float = 0.025       # link + flight controller, from the stage-1 measurement
    video_delay_s: float = 0.035       # glass-to-glass, from the stage-1 measurement
    rate_tau_s: float = 0.025          # body rate lag behind the rate-curve setpoint (sweep: 25 ms best)
    motor_tau_s: float = 0.02
    sigma_px: float = 2.0              # corner detection noise
    match_sigma: float = 3.5           # accept a detection within this many sigma ...
    match_min_px: float = 4.0          # ... but never tighter than this
    match_max_px: float = 25.0         # ... nor looser than this
    match_ratio: float = 0.6           # nearest must be this much closer than the next candidate
    refine_px: float = 3.0             # second pass: matches within this many sigma_px of the first fix
    shift_search_px: float = 120.0     # coarse step: typed detections vote for one image-wide shift
    shift_min_votes: int = 3
    shift_max_spread_px: float = 12.0  # votes must agree this well (median absolute deviation)
    accel_noise: float = 1.0           # m/s^2 / sqrt(Hz), model error in acceleration (sweep: 1.0 best)
    rate_noise: float = 0.6            # rad/s / sqrt(Hz), model error in body rates
    thrust_noise: float = 0.02         # per sqrt(s), thrust scale random walk
    history_s: float = 0.3
    lost_frames: int = 6               # frames with corners expected in view but none matched ...
    lost_inflate: float = 4.0          # ... then position/attitude variance is multiplied by this
    lost_match_max_px: float = 80.0    # and the search radius cap opens up to this until a fix
    init_pos_sigma: float = 0.05
    init_vel_sigma: float = 0.1
    init_att_sigma_deg: float = 3.0
    init_thrust_sigma: float = 0.08


@dataclass
class Nominal:
    t: float
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray        # body -> world
    w: np.ndarray        # body rates, rad/s (deterministic from sticks)
    k: float             # thrust scale
    motor: float         # normalised motor speed (collective)
    P: np.ndarray

    def copy(self) -> "Nominal":
        return Nominal(self.t, self.p.copy(), self.v.copy(), self.R.copy(), self.w.copy(), self.k, self.motor, self.P.copy())


@dataclass
class UpdateResult:
    t_capture: float
    n_detections: int
    n_matched: int
    used: bool
    rms_px: float = float("nan")
    expected: int = 0      # corners predicted in view


class GateEstimator:
    def __init__(self, corners_world: np.ndarray, camera: CameraModel, params: DroneParams | None = None,
                 cfg: EstimatorConfig | None = None) -> None:
        """corners_world: (G, C, 3) every gate's corners in the room frame (the course file)."""
        cw = np.asarray(corners_world, dtype=np.float64)
        self.per_gate = cw.shape[1] if cw.ndim == 3 else 1
        self.corners = cw.reshape(-1, 3)
        if self.per_gate != 8:
            raise ValueError("corners_world must be (G, 8, 3): 4 inner then 4 outer corners per gate")
        self.cam, self.p, self.cfg = camera, params or DroneParams(), cfg or EstimatorConfig()
        p = self.p
        self.center = np.radians(p.rates.center_dps)
        self.max_rate = np.radians(p.rates.max_dps)
        self.expo = np.array(p.rates.expo)
        self.drag = np.array(p.drag_lin)
        self.g = np.array([0.0, 0.0, p.gravity])
        self.x: Nominal | None = None
        self.history: deque = deque()            # (Nominal after the step, sticks, v_bat, dt)
        self.sticks_sent: deque = deque()        # (t, sticks) for the stick delay
        self.stats = {"frames": 0, "updates": 0, "matched": 0, "rejected": 0, "recoveries": 0}
        self.unmatched_run = 0
        self.lost = False

    # ---- set-up --------------------------------------------------------------------------------

    def init(self, t: float, pos, R=None, vel=None, motor: float = 0.0) -> None:
        c = self.cfg
        P = np.diag([c.init_pos_sigma ** 2] * 3 + [c.init_vel_sigma ** 2] * 3
                    + [math.radians(c.init_att_sigma_deg) ** 2] * 3 + [c.init_thrust_sigma ** 2])
        self.x = Nominal(t, np.asarray(pos, float).copy(), np.zeros(3) if vel is None else np.asarray(vel, float).copy(),
                         np.eye(3) if R is None else np.asarray(R, float).copy(), np.zeros(3), 1.0, motor, P)
        self.history.clear()
        self.sticks_sent.clear()

    # ---- model ---------------------------------------------------------------------------------

    def _rate_setpoint(self, sticks: np.ndarray) -> np.ndarray:
        s = np.clip(np.array([sticks[0], -sticks[1], sticks[2]]), -1, 1)
        expof = np.abs(s) * (s ** 5 * self.expo + s * (1 - self.expo))
        return s * self.center + np.maximum(self.max_rate - self.center, 0) * expof

    def _collective(self, thr_stick: float, v_bat: float) -> float:
        p = self.p
        out = min(1.0, max(0.0, (thr_stick - p.throttle_mincheck) / (1 - p.throttle_mincheck)))
        return (p.motor_idle + (1 - p.motor_idle) * out) * v_bat / p.v_ref

    def _delayed_sticks(self, t: float) -> np.ndarray:
        target = t - self.cfg.stick_delay_s
        s = None
        for ts, st in self.sticks_sent:
            if ts <= target + 1e-9:
                s = st
            else:
                break
        if s is None:
            s = self.sticks_sent[0][1] if self.sticks_sent else np.array([0, 0, 0, 0.0])
        return s

    def _propagate(self, x: Nominal, sticks: np.ndarray, v_bat: float, dt: float) -> Nominal:
        p, c = self.p, self.cfg
        y = x.copy()
        y.t = x.t + dt
        w_sp = self._rate_setpoint(sticks)
        y.w = x.w + (w_sp - x.w) * min(1.0, dt / c.rate_tau_s)
        y.motor = x.motor + (self._collective(sticks[3], v_bat) - x.motor) * min(1.0, dt / c.motor_tau_s)
        thrust_unit = 4 * p.thrust_max_n * y.motor ** 2 / p.mass_kg          # per unit thrust scale
        v_b = x.R.T @ x.v
        f_b = -self.drag * v_b / p.mass_kg + np.array([0.0, 0.0, -x.k * thrust_unit])
        a = x.R @ f_b + self.g
        y.p = x.p + x.v * dt + 0.5 * a * dt * dt
        y.v = x.v + a * dt
        y.R = x.R @ so3_exp(0.5 * (x.w + y.w) * dt)
        if y.p[2] > 0:                       # the floor holds it up (z down, floor at 0)
            y.p[2] = 0.0
            y.v[2] = min(y.v[2], 0.0)
            y.v[:2] *= 0.5 ** (dt / 0.05)
        # error-state transition
        F = np.eye(10)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 3:6] = np.eye(3) - x.R @ np.diag(self.drag / p.mass_kg) @ x.R.T * dt
        F[3:6, 6:9] = -x.R @ skew(f_b) * dt
        F[3:6, 9] = x.R @ np.array([0.0, 0.0, -thrust_unit]) * dt
        F[6:9, 6:9] = so3_exp(-y.w * dt)
        Q = np.zeros((10, 10))
        Q[3:6, 3:6] = np.eye(3) * c.accel_noise ** 2 * dt
        Q[0:3, 0:3] = np.eye(3) * (c.accel_noise * dt) ** 2 * dt / 3
        Q[6:9, 6:9] = np.eye(3) * c.rate_noise ** 2 * dt
        Q[9, 9] = c.thrust_noise ** 2 * dt
        y.P = F @ x.P @ F.T + Q
        return y

    # ---- inputs --------------------------------------------------------------------------------

    def step(self, t: float, sticks_sent, v_bat: float) -> Nominal:
        """Call at every stick send (100 Hz): `sticks_sent` are the sticks being sent now (roll,
        pitch, yaw in -1..1, throttle 0..1) and v_bat the latest battery voltage. The filter first
        moves to time t with the sticks that were in effect (sent `stick_delay` earlier), then
        records the new ones. Returns the current (delay-compensated) state estimate."""
        self.advance(t, v_bat)
        self.record(t, sticks_sent)
        return self.x

    def advance(self, t: float, v_bat: float) -> Nominal:
        """Move the estimate to time t with the sticks in effect (the first half of `step`)."""
        dt = t - self.x.t
        if dt > 0:
            used = self._delayed_sticks(self.x.t)
            self.x = self._propagate(self.x, used, v_bat, dt)
            self.history.append((self.x.copy(), used, v_bat, dt))
            while self.history and self.history[0][0].t < t - self.cfg.history_s:
                self.history.popleft()
        return self.x

    def record(self, t: float, sticks_sent) -> None:
        """The sticks sent at time t (the second half of `step`)."""
        self.sticks_sent.append((t, np.asarray(sticks_sent, dtype=np.float64)))
        while self.sticks_sent and self.sticks_sent[0][0] < t - self.cfg.history_s - self.cfg.stick_delay_s - 0.05:
            self.sticks_sent.popleft()

    def frame(self, t_arrival: float, detections: np.ndarray) -> UpdateResult:
        """A video frame's corner detections arriving at t_arrival: (n, 2) pixels, or (n, 3) with
        the detector's corner type in the last column (0-3 inner TL TR BR BL, 4-7 outer; -1 unknown)."""
        self.stats["frames"] += 1
        t_cap = t_arrival - self.cfg.video_delay_s
        det = np.asarray(detections, dtype=np.float64)
        det = det.reshape(-1, det.shape[-1] if det.ndim == 2 else 2)
        if det.shape[1] == 2:
            det = np.column_stack([det, -np.ones(len(det))])
        hist = self.history
        idx = None
        for i in range(len(hist) - 1, -1, -1):
            if hist[i][0].t <= t_cap + 1e-9:
                idx = i
                break
        if idx is None or len(det) == 0:
            return UpdateResult(t_cap, len(det), 0, False)
        x0 = hist[idx][0]
        x1, res = self._update(x0, det, t_cap)
        if not res.used:
            # corners should be in view but nothing matches: we're probably off. Widen the search.
            if res.n_detections >= 2 and getattr(res, "expected", 0) >= 2:
                self.unmatched_run += 1
                if self.unmatched_run >= self.cfg.lost_frames:
                    self.x.P[0:3, 0:3] *= self.cfg.lost_inflate
                    self.x.P[6:9, 6:9] *= self.cfg.lost_inflate
                    self.unmatched_run = 0
                    self.lost = True
                    self.stats["recoveries"] += 1
            return res
        self.unmatched_run = 0
        self.lost = False
        # replay forward from the corrected state with the stored inputs
        hist[idx] = (x1, hist[idx][1], hist[idx][2], hist[idx][3])
        x = x1
        for j in range(idx + 1, len(hist)):
            _, used, v_bat, dt = hist[j]
            x = self._propagate(x, used, v_bat, dt)
            hist[j] = (x.copy(), used, v_bat, dt)
        self.x = x
        return res

    # ---- correction ----------------------------------------------------------------------------

    def _h(self, p: np.ndarray, R: np.ndarray, idx: np.ndarray) -> np.ndarray:
        uv, _ = self.cam.project(self.corners[idx], p, R)
        return uv

    def _jacobian(self, x: Nominal, cand: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Pixels of the candidate corners w.r.t. dp and dtheta (numeric), as (2m, 10)."""
        eps = 1e-4
        H = np.zeros((2 * len(cand), 10))
        for j in range(3):
            d = np.zeros(3)
            d[j] = eps
            H[:, j] = ((self._h(x.p + d, x.R, cand) - base) / eps).reshape(-1)
            H[:, 6 + j] = ((self._h(x.p, x.R @ so3_exp(d), cand) - base) / eps).reshape(-1)
        return H

    def _match(self, det: np.ndarray, base: np.ndarray, cls: np.ndarray, radius: np.ndarray) -> list[tuple[int, int]]:
        """One-to-one matches (detection, candidate): same corner type when the detector gives one,
        within the candidate's radius, and clearly nearer than the next candidate."""
        c = self.cfg
        pairs = []
        for di in range(len(det)):
            ok = ((cls[:, 0] == det[di, 2]) | (cls[:, 1] == det[di, 2])) if det[di, 2] >= 0 else np.ones(len(cls), bool)
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                continue
            d = np.linalg.norm(base[idx] - det[di, :2], axis=1)
            o = np.argsort(d)
            best = idx[o[0]]
            if d[o[0]] > radius[best]:
                continue
            if len(o) > 1 and d[o[0]] > c.match_ratio * d[o[1]]:
                continue
            pairs.append((d[o[0]], di, best))
        pairs.sort()
        used_d, used_c, out = set(), set(), []
        for _, di, ci in pairs:
            if di not in used_d and ci not in used_c:
                used_d.add(di)
                used_c.add(ci)
                out.append((di, ci))
        return out

    def _image_shift(self, det: np.ndarray, base: np.ndarray, cls: np.ndarray) -> np.ndarray:
        c = self.cfg
        votes = []
        for d in det:
            if d[2] < 0:
                continue
            idx = np.nonzero((cls[:, 0] == d[2]) | (cls[:, 1] == d[2]))[0]
            if len(idx) == 0:
                continue
            off = d[:2] - base[idx]
            dist = np.linalg.norm(off, axis=1)
            j = int(np.argmin(dist))
            if dist[j] <= c.shift_search_px:
                votes.append(off[j])
        if len(votes) < c.shift_min_votes:
            return np.zeros(2)
        v = np.array(votes)
        med = np.median(v, axis=0)
        spread = np.median(np.linalg.norm(v - med, axis=1))
        return med if spread <= c.shift_max_spread_px else np.zeros(2)

    def _kalman(self, x: Nominal, H: np.ndarray, r: np.ndarray) -> Nominal:
        Rn = self.cfg.sigma_px ** 2
        S = H @ x.P @ H.T + np.eye(len(r)) * Rn
        K = x.P @ H.T @ np.linalg.solve(S, np.eye(len(r)))
        dx = K @ r
        y = x.copy()
        y.p = x.p + dx[0:3]
        y.v = x.v + dx[3:6]
        y.R = x.R @ so3_exp(dx[6:9])
        y.k = float(np.clip(x.k + dx[9], 0.5, 1.5))
        I_KH = np.eye(10) - K @ H
        y.P = I_KH @ x.P @ I_KH.T + K @ (np.eye(len(r)) * Rn) @ K.T   # Joseph form
        return y

    def _update(self, x: Nominal, det: np.ndarray, t_cap: float) -> tuple[Nominal, UpdateResult]:
        c = self.cfg
        uv, vis = self.cam.project(self.corners, x.p, x.R)
        cand = np.nonzero(vis)[0]
        if len(cand) == 0:
            return x, UpdateResult(t_cap, len(det), 0, False)
        base = uv[cand]
        # corner types as the camera would see them from the predicted pose (see vision.corners)
        types, alts = corner_types(uv.reshape(-1, 8, 2))
        cls = np.stack([types.reshape(-1), alts.reshape(-1)], axis=1)[cand]
        H_all = self._jacobian(x, cand, base)
        # pass 1: each corner's search radius from its predicted uncertainty
        radius = np.empty(len(cand))
        for i in range(len(cand)):
            Hi = H_all[2 * i:2 * i + 2]
            S = Hi @ x.P @ Hi.T + np.eye(2) * c.sigma_px ** 2
            radius[i] = min(c.lost_match_max_px if self.lost else c.match_max_px, max(c.match_min_px, c.match_sigma * math.sqrt(max(np.linalg.eigvalsh(S)))))
        # coarse step: an attitude error moves every corner by about the same amount; typed
        # detections vote (median) for that shift, and pass 1 searches around the shifted corners
        shift = self._image_shift(det, base, cls)
        m1 = self._match(det, base + shift, cls, radius)
        if not m1:
            self.stats["rejected"] += len(det)
            return x, UpdateResult(t_cap, len(det), 0, False, expected=len(cand))
        rows = lambda m: np.array([[2 * ci, 2 * ci + 1] for _, ci in m]).reshape(-1)
        resid = lambda m, b: (det[[di for di, _ in m], :2] - b[[ci for _, ci in m]]).reshape(-1)
        x1 = self._kalman(x, H_all[rows(m1)], resid(m1, base))
        # pass 2: re-project from the first fix and keep only tight matches; final update from the prior
        uv2, _ = self.cam.project(self.corners[cand], x1.p, x1.R)
        m2 = self._match(det, uv2, cls, np.full(len(cand), max(c.match_min_px, c.refine_px * c.sigma_px)))
        if len(m2) < 1:
            self.stats["rejected"] += len(det)
            return x, UpdateResult(t_cap, len(det), 0, False, expected=len(cand))
        r = resid(m2, base)
        y = self._kalman(x, H_all[rows(m2)], r)
        self.stats["updates"] += 1
        self.stats["matched"] += len(m2)
        self.stats["rejected"] += len(det) - len(m2)
        rms = float(np.sqrt(np.mean((det[[di for di, _ in m2], :2] - self._h(y.p, y.R, cand[[ci for _, ci in m2]])) ** 2)))
        return y, UpdateResult(t_cap, len(det), len(m2), True, rms, expected=len(cand))
