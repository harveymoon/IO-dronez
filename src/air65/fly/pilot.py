"""The pilot: what the flight computer runs every 10 ms, the same against the simulator and the
real drone.

Inputs: the time, the battery voltage (telemetry), and gate-corner detections from each video
frame (with the frame's arrival time). Output: the four sticks to send.

Phases:
  ground   disarmed on the start pad; the estimator settles on the gates it can see
  arming   armed at zero throttle (the link only arms at zero throttle), motors at idle
  takeoff  a plain controller on the estimate climbs to the first gate's height and holds level
  race     the trained policy flies, fed from the estimate (the observation the simulator gave it)
  land     estimate lost or the lap count reached: level, sink, then disarm
  done     disarmed

Safety stops (disarm at once): estimate outside the room fence, too high, too fast, or the
estimate too uncertain for too long. The operator's kill key is handled by the runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ..course import Course
from ..estimator.camera import CameraModel
from ..estimator.eskf import EstimatorConfig, GateEstimator
from ..sim.env import N_HIST, OBS_DIM
from ..sim.params import DroneParams

GROUND, ARMING, TAKEOFF, RACE, LAND, DONE = "ground", "arming", "takeoff", "race", "land", "done"


@dataclass
class PilotConfig:
    settle_s: float = 1.0              # on the ground before takeoff (estimator settles)
    arm_s: float = 0.4                 # armed at zero throttle before the climb
    takeoff_height: float | None = None  # default: the first gate's height
    takeoff_s: float = 1.6             # climb time
    handoff_err_m: float = 0.25        # hand over to the policy when this close to the climb target
    laps: int = 3
    lost_s: float = 0.5                # no camera fix for this long: land
    land_s: float = 6.0                # brake, sink at land_sink; disarm near the floor or after this
    land_sink: float = 0.6             # m/s
    land_cut_m: float = 0.08           # motors off below this height (a whoop drops 8 cm fine)
    fence_margin_m: float = 1.0        # room fence: the course's extent plus this
    ceiling_m: float = 2.5
    max_speed: float = 9.0
    max_pos_sigma_m: float = 0.35      # estimate too uncertain: land
    kp_att: float = 7.0                # takeoff/land controller gains
    kp_pos: float = 2.0
    kd_pos: float = 2.0
    kp_z: float = 0.25
    kd_z: float = 0.18
    max_tilt_deg: float = 18.0


def _euler(R: np.ndarray) -> tuple[float, float, float]:
    """Body -> world rotation to roll, pitch, yaw (ZYX, FRD)."""
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class GateProgress:
    """Which gate is next, from the estimated position crossing each gate's plane."""

    def __init__(self, course: Course, lateral_margin: float = 0.15) -> None:
        a = course.arrays()
        self.centre, self.normal, self.right = (a[k].astype(np.float64) for k in ("centre", "normal", "right"))
        self.half = np.stack([a["half_w"], a["half_h"]], 1).astype(np.float64) + lateral_margin
        self.inner = a["corners"][:, :4].astype(np.float64)
        self.g = len(self.centre)
        self.next = 0
        self.passed = 0
        self.prev: np.ndarray | None = None

    def update(self, pos: np.ndarray) -> bool:
        passed = False
        if self.prev is not None:
            k = self.next
            d0 = (self.prev - self.centre[k]) @ self.normal[k]
            d1 = (pos - self.centre[k]) @ self.normal[k]
            if d0 < 0 <= d1:
                f = d0 / (d0 - d1)
                hit = self.prev + (pos - self.prev) * f - self.centre[k]
                if abs(hit @ self.right[k]) <= self.half[k, 0] and abs(hit[2]) <= self.half[k, 1]:
                    self.next = (k + 1) % self.g
                    self.passed += 1
                    passed = True
        self.prev = pos.copy()
        return passed

    def corners(self, k: int) -> np.ndarray:
        return self.inner[(self.next + k) % self.g]


class Pilot:
    def __init__(self, course: Course, policy_path: str, camera: CameraModel | None = None,
                 params: DroneParams | None = None, ecfg: EstimatorConfig | None = None,
                 cfg: PilotConfig | None = None, device: str = "cpu") -> None:
        from ..rl.ppo import ActorCritic
        self.course, self.p, self.cfg = course, params or DroneParams(), cfg or PilotConfig()
        self.cam = camera or CameraModel()
        corners = np.array([course.corners_world(g) for g in course.gates])
        self.est = GateEstimator(corners, self.cam, self.p, ecfg)
        self.dev = torch.device(device)
        self.ac = ActorCritic().to(self.dev).eval()
        self.ac.load_state_dict(torch.load(policy_path, map_location=self.dev)["model"])
        self.gates = GateProgress(course)
        a = course.arrays()["corners"].reshape(-1, 3)
        m = self.cfg.fence_margin_m
        self.fence = (a[:, 0].min() - m, a[:, 0].max() + m, a[:, 1].min() - m, a[:, 1].max() + m)
        self.phase = GROUND
        self.t_phase = 0.0
        self.t_fix = -1e9
        self.act_hist = np.zeros((N_HIST, 4))
        self.sticks = np.array([0.0, 0.0, 0.0, 0.0])
        self.armed = False
        self.reason = ""
        self.events: list[tuple[float, str]] = []
        self.lap_times: list[float] = []
        self._climb_from = None
        self._last_lap_t = None
        self.go = True                            # False: hold on the pad until go is set (the UI's GO)

    # ---- inputs --------------------------------------------------------------------------------

    def start(self, t: float, v_bat: float) -> None:
        """On the pad, disarmed: start the estimator at the course's start pose."""
        st = self.course.start
        yaw = math.radians(st.get("yaw_deg", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        self.est.init(t, np.array(st["position"], float), R, np.zeros(3), motor=0.0)
        self.yaw0 = yaw
        self._set(GROUND, t, "on the pad")

    def frame(self, t_arrival: float, detections: np.ndarray):
        res = self.est.frame(t_arrival, detections)
        if res.used:
            self.t_fix = t_arrival
        return res

    def abort(self, t: float) -> None:
        """In the air: land where it is. On the pad: disarm."""
        if self.phase in (TAKEOFF, RACE):
            self._set(LAND, t, "abort")
        elif self.phase in (GROUND, ARMING):
            self._kill(t, "abort")

    # ---- control -------------------------------------------------------------------------------

    def _set(self, phase: str, t: float, why: str) -> None:
        self.phase, self.t_phase = phase, t
        self.events.append((t, f"{phase}: {why}"))

    def _hover_stick(self, v_bat: float) -> float:
        p, x = self.p, self.est.x
        motor = math.sqrt(p.mass_kg * p.gravity / (4 * p.thrust_max_n * max(x.k, 0.5)))
        out = (motor * p.v_ref / max(v_bat, 3.0) - p.motor_idle) / (1 - p.motor_idle)
        return p.throttle_mincheck + max(0.0, out) * (1 - p.throttle_mincheck)

    def _rate_to_stick(self, rate_rad: float, axis: int) -> float:
        rc = self.p.rates
        c, mx = rc.center_dps[axis], rc.max_dps[axis]
        r = abs(math.degrees(rate_rad))
        k = max(mx - c, 0.0)                      # expo 0: rate = s*c + k*s*|s|
        s = r / c if k == 0 else (-c + math.sqrt(c * c + 4 * k * r)) / (2 * k)
        return math.copysign(min(s, 1.0), rate_rad)

    def _hold(self, target: np.ndarray, v_bat: float, sink: bool = False) -> np.ndarray:
        """Level-ish hold of a position (or a slow sink) from the estimate."""
        c, x = self.cfg, self.est.x
        e = target - x.p
        acc = c.kp_pos * e[:2] - c.kd_pos * x.v[:2]
        roll, pitch, yaw = _euler(x.R)
        cy, sy = math.cos(yaw), math.sin(yaw)
        a_fwd, a_right = cy * acc[0] + sy * acc[1], -sy * acc[0] + cy * acc[1]
        lim = math.radians(c.max_tilt_deg)
        pitch_des = max(-lim, min(lim, -a_fwd / self.p.gravity))
        roll_des = max(-lim, min(lim, a_right / self.p.gravity))
        p_cmd = c.kp_att * (roll_des - roll)
        q_cmd = c.kp_att * (pitch_des - pitch)
        r_cmd = c.kp_att * 0.5 * _wrap(self.yaw0 - yaw)
        hover = self._hover_stick(v_bat)
        if sink:                                  # hold a steady sink (z down: v_z > 0 is sinking)
            thr = hover + 1.5 * c.kd_z * (x.v[2] - c.land_sink)
        else:                                     # target above (e_z < 0) or sinking (v_z > 0): more
            thr = hover - c.kp_z * e[2] + c.kd_z * x.v[2]
        tilt = max(math.cos(roll) * math.cos(pitch), 0.5)
        thr = thr + hover * (1 / tilt - 1)        # make up for lift lost to tilt
        return np.array([self._rate_to_stick(p_cmd, 0), -self._rate_to_stick(q_cmd, 1),
                         self._rate_to_stick(r_cmd, 2), float(np.clip(thr, 0.0, 0.95))])

    def _obs(self, v_bat: float) -> torch.Tensor:
        x = self.est.x
        R = x.R
        Rt = R.T
        v_body = Rt @ x.v
        rel = np.stack([self.gates.corners(0), self.gates.corners(1)]).reshape(8, 3) - x.p
        rel_body = (rel @ R) / 3.0
        o = np.concatenate([R.reshape(9), v_body / 5.0, x.w / 10.0, rel_body.reshape(24), [-x.p[2] / 2.0],
                            [(v_bat - 3.9) / 0.3], self.act_hist.reshape(-1)])
        assert o.shape == (OBS_DIM,)
        return torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None]

    def _safety(self, t: float) -> str:
        c, x = self.cfg, self.est.x
        if not (self.fence[0] < x.p[0] < self.fence[1] and self.fence[2] < x.p[1] < self.fence[3]):
            return "estimate left the fence"
        if -x.p[2] > c.ceiling_m:
            return "estimate above the ceiling"
        if np.linalg.norm(x.v) > c.max_speed:
            return "estimate too fast"
        return ""

    def tick(self, t: float, v_bat: float) -> tuple[np.ndarray, bool]:
        """Every 10 ms, just before sending: returns (sticks: roll, pitch, yaw in -1..1, throttle
        0..1; armed). The estimator is moved to t, the sticks decided, and recorded as sent at t."""
        c = self.cfg
        x = self.est.advance(t, v_bat)
        sticks, armed = self._decide(t, v_bat, x)
        self.est.record(t, sticks if armed else np.zeros(4))
        return sticks, armed

    def _decide(self, t: float, v_bat: float, x) -> tuple[np.ndarray, bool]:
        c = self.cfg
        if self.phase in (ARMING, TAKEOFF, RACE, LAND):
            passed = self.gates.update(x.p)
            if passed and self.phase == RACE and self.gates.passed % self.gates.g == 0:
                lap_t = t - (self._last_lap_t if self._last_lap_t is not None else self.t_phase)
                self.lap_times.append(lap_t)
                self._last_lap_t = t
                self.events.append((t, f"lap {len(self.lap_times)}: {lap_t:.2f} s"))
            why = self._safety(t)
            if why:
                return self._kill(t, why)
            sig = math.sqrt(max(np.trace(x.P[0:3, 0:3]), 0.0))
            if self.phase != LAND and (t - self.t_fix > c.lost_s or sig > c.max_pos_sigma_m):
                self._set(LAND, t, "lost the gates" if t - self.t_fix > c.lost_s else f"position uncertain ({sig:.2f} m)")
        if self.phase == GROUND:
            sticks = np.array([0.0, 0.0, 0.0, 0.0])
            if self.go and t - self.t_phase >= c.settle_s and t - self.t_fix < 0.2:
                self.armed = True
                self._set(ARMING, t, "arm")
        elif self.phase == ARMING:
            sticks = np.array([0.0, 0.0, 0.0, 0.0])
            if t - self.t_phase >= c.arm_s:
                self._climb_from = x.p.copy()
                h = c.takeoff_height if c.takeoff_height is not None else -self.course.gates[0].position[2]
                self._climb_to = np.array([x.p[0], x.p[1], -h])
                self._set(TAKEOFF, t, f"climb to {h:.2f} m")
        elif self.phase == TAKEOFF:
            f = min(1.0, (t - self.t_phase) / c.takeoff_s)
            f = f * f * (3 - 2 * f)
            tgt = self._climb_from + (self._climb_to - self._climb_from) * f
            sticks = self._hold(tgt, v_bat)
            if f >= 1.0 and np.linalg.norm(self._climb_to - x.p) < c.handoff_err_m:
                self._set(RACE, t, "policy has control")
        elif self.phase == RACE:
            a = self.ac.act(self._obs(v_bat), deterministic=True)[0].cpu().numpy().astype(np.float64)
            a = np.clip(a, -1, 1)
            sticks = np.array([a[0], a[1], a[2], (a[3] + 1) / 2])
            if len(self.lap_times) >= c.laps:
                self._set(LAND, t, f"{c.laps} laps done")
        elif self.phase == LAND:
            sticks = self._hold(np.array([x.p[0], x.p[1], 0.0]), v_bat, sink=True)
            if t - self.t_phase > c.land_s or (-x.p[2] < c.land_cut_m and t - self.t_phase > 0.3):
                return self._kill(t, "landed")
        else:
            sticks = np.zeros(4)
        self.sticks = sticks
        self.act_hist = np.vstack([[sticks[0], sticks[1], sticks[2], 2 * sticks[3] - 1], self.act_hist[:-1]])
        return sticks, self.armed

    def _kill(self, t: float, why: str) -> tuple[np.ndarray, bool]:
        self.armed = False
        self.reason = why
        self.sticks = np.zeros(4)
        if self.phase != DONE:
            self._set(DONE, t, why)
        return self.sticks, False
