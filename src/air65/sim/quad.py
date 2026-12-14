"""Batched Air65 simulator: N drones in parallel on the GPU.

`step(sticks)` advances one control period (default 10 ms = the 100 Hz stick rate) in PID-loop
substeps (default 2 kHz). Each drone has its own stick delay (link + flight controller), sampled
per episode for domain randomisation. Frames as in params.py: world z down, body FRD.

The substep is a pure function over a dict of state tensors (`self.s`), so `compile=True` can
fuse it with torch.compile (needs triton-windows); without it, the same code runs eagerly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import betaflight as bf
from .params import DroneParams


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Body -> world rotation matrices (N, 3, 3) from unit quaternions (w, x, y, z)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def euler_to_quat(roll, pitch, yaw) -> torch.Tensor:
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)


def quat_to_euler(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return torch.stack([roll, pitch, yaw], -1)


@dataclass
class PhysConsts:
    dt: float
    substeps: int
    inertia: torch.Tensor
    drag_lin: torch.Tensor
    drag_quad: float
    torque_arm: torch.Tensor      # (4, 3): torque per newton of thrust, per motor
    thrust_max: float
    thrust_lin: float
    tau_up: float
    tau_down: float
    v_ref: float
    v_full: float
    v_empty: float
    capacity_ah: float
    r_int: float
    induced_k: float              # 1 / sqrt(2 rho A)
    prop_eff: float
    gravity: float
    gyro_noise: float
    floor_damp: torch.Tensor      # (3,)


def substep(s: dict, hist: torch.Tensor, k: torch.Tensor, pc: PhysConsts, cc: bf.ControllerConsts) -> dict:
    """One PID-loop step for every drone. hist (N, D, 4): sticks of this control step and earlier
    ones; k: index of this substep within the control step (0-dim tensor)."""
    n = hist.shape[0]
    dt = pc.dt
    # the stick each drone sees now, `delay` substeps late
    back = torch.div(s["delay"] - k + pc.substeps - 1, pc.substeps, rounding_mode="floor").clamp(0, hist.shape[1] - 1)
    sticks = hist[torch.arange(n, device=hist.device), back]

    gyro = torch.rad2deg(s["omega"]) + torch.randn_like(s["omega"]) * pc.gyro_noise
    active = s["armed"] & ~s["crashed"]
    motor_cmd, ctrl = bf.pid_step(s, sticks, gyro, active, cc)

    # motors: first-order speed lag towards a voltage-scaled target
    target = motor_cmd * (s["v_bat"] / pc.v_ref)[:, None]
    w0 = s["motor_w"]
    tau = torch.where(target > w0, pc.tau_up, pc.tau_down)
    w = w0 + (target - w0) * (dt / tau).clamp(max=1)
    wc = w.clamp(min=0)
    thrust = pc.thrust_max * s["thrust_scale"][:, None] * (pc.thrust_lin * wc + (1 - pc.thrust_lin) * wc * wc)

    # battery: ideal induced power / efficiency -> current -> sag
    p_ind = thrust.clamp(min=0).pow(1.5).sum(1) * pc.induced_k
    current = p_ind / pc.prop_eff / s["v_bat"].clamp(min=2.5)
    v_oc = s["v_oc"] - current * dt / 3600 / pc.capacity_ah * (pc.v_full - pc.v_empty)
    v_bat = v_oc - current * pc.r_int

    # forces and torques in the body frame
    q, vel, omega = s["quat"], s["vel"], s["omega"]
    R = quat_to_mat(q)
    v_body = (R.transpose(1, 2) @ vel[:, :, None])[:, :, 0]
    f_body = -pc.drag_lin * v_body - pc.drag_quad * v_body.norm(dim=1, keepdim=True) * v_body
    f_body = f_body - torch.stack([torch.zeros_like(p_ind), torch.zeros_like(p_ind), thrust.sum(1)], 1)
    tau_body = thrust @ pc.torque_arm
    omega_dot = (tau_body - torch.cross(omega, pc.inertia * omega, dim=1)) / pc.inertia
    acc = (R @ f_body[:, :, None])[:, :, 0] / s["mass"][:, None]
    acc = acc + torch.tensor([0.0, 0.0, 1.0], device=acc.device) * pc.gravity

    # integrate (semi-implicit Euler), only drones still flying
    fly = ~s["crashed"]
    f1 = fly[:, None]
    omega_n = torch.where(f1, omega + omega_dot * dt, omega)
    vel_n = torch.where(f1, vel + acc * dt, vel)
    pos_n = torch.where(f1, s["pos"] + vel_n * dt, s["pos"])
    qn = q + quat_mul(q, torch.cat([torch.zeros_like(p_ind)[:, None], omega_n * 0.5 * dt], 1))
    quat_n = torch.where(f1, qn / qn.norm(dim=1, keepdim=True), q)

    # floor (z = 0): hitting it fast or tilted is a crash; gently, it holds the drone up
    on_floor = pos_n[:, 2] >= 0
    hard = on_floor & ((vel_n[:, 2] > 1.5) | (R[:, 2, 2] < 0.5))
    crashed = s["crashed"] | (hard & fly)
    soft = (on_floor & ~hard)[:, None]
    pos_n = torch.where(on_floor[:, None], pos_n * torch.tensor([1.0, 1.0, 0.0], device=pos_n.device), pos_n)
    vel_floor = vel_n * pc.floor_damp
    vel_floor = torch.where(vel_n[:, 2:3] > 0, vel_floor, vel_floor + vel_n * torch.tensor([0.0, 0.0, 1.0], device=vel_n.device))
    vel_n = torch.where(soft, vel_floor, vel_n)

    out = dict(s)
    out.update(ctrl)
    out.update(pos=pos_n, vel=vel_n, quat=quat_n, omega=omega_n, motor_w=w, v_oc=v_oc, v_bat=v_bat,
               current=current, crashed=crashed, gyro=gyro, t=s["t"] + dt)
    return out


class QuadSim:
    STATE_DEFAULTS = {"pos": (0.0, 0.0, -1.0), "vel": (0.0, 0.0, 0.0), "quat": (1.0, 0.0, 0.0, 0.0)}

    def __init__(self, n: int, params: DroneParams | None = None, device: str | torch.device = "cuda",
                 control_hz: float = 100.0, max_delay_ms: float = 60.0, seed: int = 0,
                 compile: bool = False) -> None:
        self.n, self.p = n, params or DroneParams()
        self.device = torch.device(device)
        torch.manual_seed(seed)
        p, dev = self.p, self.device
        self.substeps = int(round(p.pid_hz / control_hz))
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
        mix = bf.quadx_mixer(p.props_out, dev)
        self.pc = PhysConsts(
            dt=1.0 / p.pid_hz, substeps=self.substeps, inertia=f(p.inertia), drag_lin=f(p.drag_lin),
            drag_quad=p.drag_quad,
            torque_arm=torch.stack([mix[:, 0] * p.arm_m, mix[:, 1] * p.arm_m, mix[:, 2] * p.torque_per_thrust_m], 1),
            thrust_max=p.thrust_max_n, thrust_lin=p.thrust_lin, tau_up=p.motor_tau_up_s, tau_down=p.motor_tau_down_s,
            v_ref=p.v_ref, v_full=p.v_full, v_empty=p.v_empty, capacity_ah=p.capacity_mah / 1000,
            r_int=p.r_internal_ohm, induced_k=1 / math.sqrt(2 * p.air_density * p.prop_disk_m2),
            prop_eff=p.prop_efficiency, gravity=p.gravity, gyro_noise=p.gyro_noise_dps,
            floor_damp=f([0.99, 0.99, 0.0]))
        self.cc = bf.ControllerConsts.from_params(p, dev)
        self.max_delay_sub = int(round(max_delay_ms / 1000 * p.pid_hz))
        self.hist_len = self.max_delay_sub // self.substeps + 2
        self.hist = torch.zeros(n, self.hist_len, 4, device=dev)
        self._k = [torch.tensor(k, device=dev) for k in range(self.substeps)]
        z = lambda *shape: torch.zeros(n, *shape, device=dev)
        self.s = {"pos": z(3), "vel": z(3), "quat": z(4), "omega": z(3), "motor_w": z(4), "gyro": z(3),
                  "v_oc": z(), "v_bat": z(), "current": z(), "t": z(), "thrust_scale": z(), "mass": z(),
                  "delay": torch.zeros(n, dtype=torch.long, device=dev),
                  "armed": torch.zeros(n, dtype=torch.bool, device=dev),
                  "crashed": torch.zeros(n, dtype=torch.bool, device=dev),
                  **bf.init_state(n, dev)}
        self._substep = torch.compile(substep, fullgraph=True, dynamic=False) if compile else substep
        self.reset()

    # ---- state views ---------------------------------------------------------------------------

    def __getattr__(self, name):
        s = self.__dict__.get("s")
        if s is not None and name in s:
            return s[name]
        raise AttributeError(name)

    def euler(self) -> torch.Tensor:
        return quat_to_euler(self.s["quat"])

    # ---- episode control -------------------------------------------------------------------------

    def reset(self, mask: torch.Tensor | None = None, pos=None, vel=None, quat=None, armed: bool = True,
              delay_ms=None, v_oc=None, thrust_scale=None, mass_kg=None, spinning: bool = True) -> None:
        """Reset the drones in `mask` (all if None). Per-drone values may be tensors (len = mask.sum()).
        With `spinning`, armed drones start with motors and throttle at hover (a mid-air start)."""
        m = torch.ones(self.n, dtype=torch.bool, device=self.device) if mask is None else mask
        k = int(m.sum())
        s = self.s

        def put(key, val, default):
            v = default if val is None else val
            t = s[key]
            t[m] = torch.as_tensor(v, dtype=t.dtype, device=self.device).expand(k, *t.shape[1:]).clone()

        put("pos", pos, self.STATE_DEFAULTS["pos"])
        put("vel", vel, self.STATE_DEFAULTS["vel"])
        put("quat", quat, self.STATE_DEFAULTS["quat"])
        put("v_oc", v_oc, self.p.v_full)
        put("thrust_scale", thrust_scale, 1.0)
        put("mass", mass_kg, self.p.mass_kg)
        d = 0.0 if delay_ms is None else torch.as_tensor(delay_ms, dtype=torch.float32, device=self.device) / 1000 * self.p.pid_hz
        put("delay", torch.as_tensor(d).round().clamp(0, self.max_delay_sub).long(), 0)
        for key in ("omega", "motor_w", "gyro", "current", "t", *bf.CTRL_KEYS):
            s[key][m] = 0
        s["v_bat"][m] = s["v_oc"][m]
        s["armed"][m] = armed
        s["crashed"][m] = False
        self.hist[m] = 0
        if spinning and armed:
            stick = self.hover_throttle()
            out = self._mixer_throttle(stick)
            for key in ("thr1", "thr2", "thr"):
                s[key][m] = out
            s["air_on"][m] = 1.0
            self.hist[m, :, 3] = stick
            s["motor_w"][m] = (self.p.motor_idle + (1 - self.p.motor_idle) * out) * self.p.v_full / self.p.v_ref

    def _mixer_throttle(self, stick: float) -> float:
        mc = self.p.throttle_mincheck
        return min(1.0, max(0.0, (stick - mc) / (1 - mc)))

    def hover_throttle(self) -> float:
        """Throttle stick (0..1) that holds a level hover at full charge, with sag, ignoring drag."""
        p = self.p
        t_each = p.mass_kg * p.gravity / 4
        a = p.thrust_lin
        frac = t_each / p.thrust_max_n
        w = math.sqrt(frac) if a == 0 else (-a + math.sqrt(a * a + 4 * (1 - a) * frac)) / (2 * (1 - a))
        p_ind = 4 * t_each ** 1.5 / math.sqrt(2 * p.air_density * p.prop_disk_m2)
        v = p.v_full
        for _ in range(5):
            v = p.v_full - p_ind / p.prop_efficiency / v * p.r_internal_ohm
        cmd = w * p.v_ref / v
        out = (cmd - p.motor_idle) / (1 - p.motor_idle)          # mixer throttle
        return float(p.throttle_mincheck + (1 - p.throttle_mincheck) * out)   # stick, past min_check

    # ---- stepping ------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, sticks: torch.Tensor) -> None:
        """sticks (N, 4): roll, pitch, yaw in [-1, 1], throttle in [0, 1]. Advances 1 / control_hz."""
        self.hist = torch.cat([sticks[:, None].float(), self.hist[:, :-1]], 1)
        s = self.s
        for k in self._k:
            s = self._substep(s, self.hist, k, self.pc, self.cc)
        self.s = s

    # back-compat for the controller's smoothed setpoint
    @property
    def setpoint(self) -> torch.Tensor:
        return self.s["sp"]
