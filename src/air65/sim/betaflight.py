"""Betaflight's rate-mode controller, batched in torch: sticks -> setpoints -> PID -> mixer.

A first port from memory of Betaflight 4.x (rc.c applyActualRates, pid.c, mixer.c). Simplified:
no dynamic notch, no TPA, no anti-gravity, no iterm relax, no throttle boost, D on gyro with one
PT1. Scaling constants are Betaflight's. To be checked against the source and fitted to blackbox.

Written as a pure function over a dict of state tensors so torch.compile can fuse it.
All (N, 3) tensors are roll/pitch/yaw in the FRD body frame and deg/s: p + = right wing down,
q + = nose up, r + = nose right. Pitch stick forward (+) asks for nose down: q_sp = -rate(pitch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .params import DroneParams

PTERM_SCALE = 0.032029
ITERM_SCALE = 0.244381
DTERM_SCALE = 0.000529
FEEDFORWARD_SCALE = 0.013754
PID_MIXER_SCALING = 1000.0

CTRL_KEYS = ("iterm", "gyro_f", "dterm_f", "prev_gyro", "sp", "prev_sp")


def pt1_alpha(cutoff_hz: float, dt: float) -> float:
    rc = 1.0 / (2 * math.pi * cutoff_hz)
    return dt / (rc + dt)


def actual_rates(stick: torch.Tensor, center: torch.Tensor, max_rate: torch.Tensor, expo: torch.Tensor) -> torch.Tensor:
    """Betaflight "Actual" rates: stick in [-1, 1] -> deg/s."""
    a = stick.abs()
    expof = a * (stick.pow(5) * expo + stick * (1 - expo))
    return stick * center + torch.clamp(max_rate - center, min=0) * expof


def quadx_mixer(props_out: bool, device=None) -> torch.Tensor:
    """(4, 3) roll/pitch/yaw mix per motor, Betaflight motor order:
    1 rear-right, 2 front-right, 3 rear-left, 4 front-left. Signs follow the FRD rates above, so
    the same table gives the physics' torque directions (see quad.py)."""
    pos = torch.tensor([[-1, 1], [1, 1], [-1, -1], [1, -1]], dtype=torch.float32)  # (x fwd, y right)
    # props-in: rear-right and front-left spin clockwise seen from above; props-out reverses
    cw = torch.tensor([1, -1, -1, 1], dtype=torch.float32) * (-1 if props_out else 1)
    roll = -pos[:, 1]     # more thrust on the left (y < 0) rolls right
    pitch = pos[:, 0]     # more thrust in front pitches nose up
    yaw = -cw             # a clockwise prop pushes the body anticlockwise (nose left)
    return torch.stack([roll, pitch, yaw], dim=1).to(device)


@dataclass
class ControllerConsts:
    dt: float
    center: torch.Tensor
    max_rate: torch.Tensor
    expo: torch.Tensor
    kp: torch.Tensor
    ki: torch.Tensor
    kd: torch.Tensor
    kf: torch.Tensor
    pid_limit: torch.Tensor
    iterm_limit: float
    a_gyro: float
    a_dterm: float
    a_rc: float
    mix_t: torch.Tensor   # (3, 4)
    idle: float

    @classmethod
    def from_params(cls, p: DroneParams, device) -> "ControllerConsts":
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        dt = 1.0 / p.pid_hz
        g = p.pids
        return cls(dt, f(p.rates.center_dps), f(p.rates.max_dps), f(p.rates.expo),
                   f(g.p) * PTERM_SCALE, f(g.i) * ITERM_SCALE, f(g.d) * DTERM_SCALE,
                   f(g.f) / 100.0 * FEEDFORWARD_SCALE,
                   f([g.pidsum_limit, g.pidsum_limit, g.pidsum_limit_yaw]), g.iterm_limit,
                   pt1_alpha(p.gyro_lpf_hz, dt), pt1_alpha(p.dterm_lpf_hz, dt), pt1_alpha(p.rc_smooth_hz, dt),
                   quadx_mixer(p.props_out, device).T.contiguous(), p.motor_idle)


def init_state(n: int, device) -> dict[str, torch.Tensor]:
    st = {k: torch.zeros(n, 3, device=device) for k in CTRL_KEYS}
    st["thr"] = torch.zeros(n, device=device)
    return st


def setpoint_target(sticks: torch.Tensor, c: ControllerConsts) -> torch.Tensor:
    """sticks (N, 4): roll, pitch, yaw in [-1, 1], throttle in [0, 1] -> target rates (N, 3)."""
    rpy = torch.stack([sticks[:, 0], -sticks[:, 1], sticks[:, 2]], dim=1).clamp(-1, 1)
    return actual_rates(rpy, c.center, c.max_rate, c.expo)


def pid_step(s: dict, sticks: torch.Tensor, gyro_dps: torch.Tensor, armed: torch.Tensor,
             c: ControllerConsts) -> tuple[torch.Tensor, dict]:
    """One PID loop. Returns motor outputs (N, 4) in [0, 1] (0 when disarmed) and the new state."""
    target = setpoint_target(sticks, c)
    prev_sp = s["sp"]
    sp = prev_sp + c.a_rc * (target - prev_sp)                     # RC smoothing (PT1)
    thr_s = s["thr"] + c.a_rc * (sticks[:, 3].clamp(0, 1) - s["thr"])
    gyro_f = s["gyro_f"] + c.a_gyro * (gyro_dps - s["gyro_f"])     # gyro LPF

    err = sp - gyro_f
    pterm = c.kp * err
    iterm = (s["iterm"] + c.ki * err * c.dt).clamp(-c.iterm_limit, c.iterm_limit)
    d_raw = -(gyro_f - s["prev_gyro"]) / c.dt                       # D on measurement
    dterm_f = s["dterm_f"] + c.a_dterm * (d_raw - s["dterm_f"])
    ff = c.kf * (sp - prev_sp) / c.dt
    pidsum = torch.maximum(torch.minimum(pterm + iterm + c.kd * dterm_f + ff, c.pid_limit), -c.pid_limit)

    # mixer with airmode
    mix = (pidsum / PID_MIXER_SCALING) @ c.mix_t                     # (N, 4)
    mmax, mmin = mix.max(dim=1).values, mix.min(dim=1).values
    rng = mmax - mmin
    over = rng > 1.0
    mix = torch.where(over[:, None], mix / rng.clamp(min=1e-6)[:, None], mix)
    thr = torch.where(over, torch.full_like(thr_s, 0.5), torch.minimum(torch.maximum(thr_s, -mmin), 1.0 - mmax))
    motor = c.idle + (1 - c.idle) * (mix + thr[:, None]).clamp(0, 1)

    a = armed[:, None]
    new = {"iterm": torch.where(a, iterm, torch.zeros_like(iterm)), "gyro_f": gyro_f, "dterm_f": dterm_f,
           "prev_gyro": gyro_f, "sp": sp, "prev_sp": prev_sp, "thr": thr_s}
    return torch.where(a, motor, torch.zeros_like(motor)), new
