"""Betaflight's rate-mode controller, batched in torch: sticks -> setpoints -> PID -> mixer.

Ported from Betaflight 4.5 (rc.c, pid.c, mixer.c) and checked against the 4.5.5 source. Modelled:
Actual rates; throttle min_check deadzone; RC smoothing as Betaflight's PT3 at its auto cutoff;
gyro PT1; P with TPA and the yaw P lowpass; I with iterm relax (setpoint), windup limiting
(dynCi) and the reset until airmode activates; D on filtered gyro through the dynamic D lowpass
and a second PT1; QuadX mixer with airmode's clamp. Not modelled: notches/RPM filter (no motor
noise in the sim), feedforward's full pipeline (stock Air65 has F = 0; a plain derivative stands
in), anti-gravity, throttle boost, d_min.

Pure function over a dict of state tensors so torch.compile can fuse it. (N, 3) tensors are
roll/pitch/yaw in the FRD body frame and deg/s: p + = right wing down, q + = nose up, r + = nose
right. Pitch stick forward (+) asks for nose down: q_sp = -rate(pitch).

Betaflight's own frame is FLU. Blackbox -> this frame (for system ID):
  p = gyroADC[0], q = -gyroADC[1], r = -gyroADC[2]; setpoint[] and axisP/I/D/F/Sum the same way;
  rcCommand[0] + = roll right, rcCommand[1] + = pitch forward (nose down), rcCommand[2] is
  NEGATIVE for yaw right (all +-500); motor[0..3] = rear-right, front-right, rear-left,
  front-left in DShot units, normalised (m - 48) / 1999.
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
PT3_CUTOFF_CORRECTION = 1.961459177   # 1 / sqrt(2^(1/3) - 1)

VEC_KEYS = ("iterm", "gyro_f", "dterm_f", "dterm_f2", "prev_gyro", "sp1", "sp2", "sp", "prev_sp", "sp_relax")
SCALAR_KEYS = ("thr1", "thr2", "thr", "p_yaw", "mix_range", "air_on")
CTRL_KEYS = VEC_KEYS + SCALAR_KEYS


def pt1_alpha(cutoff_hz: float, dt: float) -> float:
    rc = 1.0 / (2 * math.pi * cutoff_hz)
    return dt / (rc + dt)


def actual_rates(stick: torch.Tensor, center: torch.Tensor, max_rate: torch.Tensor, expo: torch.Tensor) -> torch.Tensor:
    """Betaflight "Actual" rates (rc.c applyActualRates): stick in [-1, 1] -> deg/s."""
    a = stick.abs()
    expof = a * (stick.pow(5) * expo + stick * (1 - expo))
    return stick * center + torch.clamp(max_rate - center, min=0) * expof


def quadx_mixer(props_out: bool, device=None) -> torch.Tensor:
    """(4, 3) roll/pitch/yaw mix per motor, Betaflight motor order:
    1 rear-right, 2 front-right, 3 rear-left, 4 front-left. props_out = Betaflight's
    yaw_motors_reversed ON. Signs follow the FRD rates above, so the same table gives the
    physics' torque directions (see quad.py)."""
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
    a_rc: float            # each of the PT3's three stages
    a_relax: float
    a_yaw_p: float
    a_dterm2: float
    dterm_min: float
    dterm_max: float
    dterm_expo: float
    tpa_mult: float
    tpa_break: float
    tpa_p: float           # 1.0 if TPA scales P too, else 0.0
    windup_inv: float
    relax_dps: float
    relax_mask: torch.Tensor   # (3,): 1 on roll and pitch
    mincheck: float
    air_activate: float
    mix_t: torch.Tensor    # (3, 4)
    idle: float

    @classmethod
    def from_params(cls, p: DroneParams, device) -> "ControllerConsts":
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        dt = 1.0 / p.pid_hz
        g = p.pids
        rc_cut = max(15.0, p.rx_hz * 1.5 / (1 + p.rc_smoothing_factor / 10))
        return cls(
            dt=dt, center=f(p.rates.center_dps), max_rate=f(p.rates.max_dps), expo=f(p.rates.expo),
            kp=f(g.p) * PTERM_SCALE, ki=f(g.i) * ITERM_SCALE, kd=f(g.d) * DTERM_SCALE,
            kf=f(g.f) / 100.0 * FEEDFORWARD_SCALE,
            pid_limit=f([g.pidsum_limit, g.pidsum_limit, g.pidsum_limit_yaw]), iterm_limit=g.iterm_limit,
            a_gyro=pt1_alpha(p.gyro_lpf_hz, dt), a_rc=pt1_alpha(rc_cut * PT3_CUTOFF_CORRECTION, dt),
            a_relax=pt1_alpha(g.iterm_relax_hz, dt), a_yaw_p=pt1_alpha(g.yaw_lowpass_hz, dt),
            a_dterm2=pt1_alpha(p.dterm_lpf2_hz, dt), dterm_min=p.dterm_dyn_min_hz, dterm_max=p.dterm_dyn_max_hz,
            dterm_expo=p.dterm_dyn_expo / 10.0,
            tpa_mult=g.tpa_rate / (1 - g.tpa_breakpoint), tpa_break=g.tpa_breakpoint, tpa_p=1.0 if g.tpa_on_p else 0.0,
            windup_inv=1.0 / (1 - g.iterm_windup), relax_dps=g.iterm_relax_dps, relax_mask=f([1.0, 1.0, 0.0]),
            mincheck=p.throttle_mincheck, air_activate=g.airmode_activate,
            mix_t=quadx_mixer(p.props_out, device).T.contiguous(), idle=p.motor_idle)


def init_state(n: int, device) -> dict[str, torch.Tensor]:
    st = {k: torch.zeros(n, 3, device=device) for k in VEC_KEYS}
    st.update({k: torch.zeros(n, device=device) for k in SCALAR_KEYS})
    return st


def setpoint_target(sticks: torch.Tensor, c: ControllerConsts) -> torch.Tensor:
    """sticks (N, 4): roll, pitch, yaw in [-1, 1], throttle in [0, 1] -> target rates (N, 3)."""
    rpy = torch.stack([sticks[:, 0], -sticks[:, 1], sticks[:, 2]], dim=1).clamp(-1, 1)
    return actual_rates(rpy, c.center, c.max_rate, c.expo)


def pid_step(s: dict, sticks: torch.Tensor, gyro_dps: torch.Tensor, armed: torch.Tensor,
             c: ControllerConsts) -> tuple[torch.Tensor, dict]:
    """One PID loop. Returns motor outputs (N, 4) in [0, 1] (0 when disarmed) and the new state."""
    # sticks -> smoothed setpoint and throttle (PT3 = three PT1 stages)
    target = setpoint_target(sticks, c)
    sp1 = s["sp1"] + c.a_rc * (target - s["sp1"])
    sp2 = s["sp2"] + c.a_rc * (sp1 - s["sp2"])
    prev_sp = s["sp"]
    sp = prev_sp + c.a_rc * (sp2 - prev_sp)
    thr_in = ((sticks[:, 3] - c.mincheck) / (1 - c.mincheck)).clamp(0, 1)
    thr1 = s["thr1"] + c.a_rc * (thr_in - s["thr1"])
    thr2 = s["thr2"] + c.a_rc * (thr1 - s["thr2"])
    thr_s = s["thr"] + c.a_rc * (thr2 - s["thr"])
    air_on = torch.maximum(s["air_on"], (thr_in >= c.air_activate).float())

    gyro_f = s["gyro_f"] + c.a_gyro * (gyro_dps - s["gyro_f"])
    err = sp - gyro_f
    tpa = 1 - c.tpa_mult * (thr_s - c.tpa_break).clamp(min=0)

    # P, with TPA and the yaw lowpass
    pterm = c.kp * err * (1 + (tpa[:, None] - 1) * c.tpa_p)
    p_yaw = s["p_yaw"] + c.a_yaw_p * (pterm[:, 2] - s["p_yaw"])
    pterm = torch.cat([pterm[:, :2], p_yaw[:, None]], 1)

    # I, with iterm relax on roll/pitch, windup limiting and the airmode-activation reset
    sp_relax = s["sp_relax"] + c.a_relax * (sp - s["sp_relax"])
    relax = (1 - (sp - sp_relax).abs() / c.relax_dps).clamp(min=0)
    relax = 1 + (relax - 1) * c.relax_mask
    dyn_ci = ((1 - s["mix_range"]) * c.windup_inv).clamp(0, 1)
    iterm = (s["iterm"] + c.ki * err * relax * c.dt * dyn_ci[:, None]).clamp(-c.iterm_limit, c.iterm_limit)
    iterm = iterm * air_on[:, None]

    # D on filtered gyro: dynamic PT1 on throttle, then a static PT1; TPA
    d_raw = -(gyro_f - s["prev_gyro"]) / c.dt
    fc = c.dterm_min + (c.dterm_max - c.dterm_min) * (thr_s * (1 - thr_s) * c.dterm_expo + thr_s)
    a_d = c.dt / (1 / (2 * math.pi * fc) + c.dt)
    dterm_f = s["dterm_f"] + a_d[:, None] * (d_raw - s["dterm_f"])
    dterm_f2 = s["dterm_f2"] + c.a_dterm2 * (dterm_f - s["dterm_f2"])
    dterm = c.kd * dterm_f2 * tpa[:, None]

    ff = c.kf * (sp - prev_sp) / c.dt
    pidsum = torch.maximum(torch.minimum(pterm + iterm + dterm + ff, c.pid_limit), -c.pid_limit)

    # mixer with airmode (mixer.c applyMixerAdjustment): normalise if the mix spans > 1, then
    # clamp throttle so no motor leaves 0..1
    mix = (pidsum / PID_MIXER_SCALING) @ c.mix_t                     # (N, 4)
    mmax, mmin = mix.max(dim=1).values, mix.min(dim=1).values
    rng = mmax - mmin
    scale = torch.where(rng > 1.0, 1 / rng.clamp(min=1e-6), torch.ones_like(rng))
    mix = mix * scale[:, None]
    thr = torch.minimum(torch.maximum(thr_s, -mmin * scale), 1.0 - mmax * scale)
    motor = c.idle + (1 - c.idle) * (mix + thr[:, None]).clamp(0, 1)

    a = armed[:, None]
    new = {"iterm": torch.where(a, iterm, torch.zeros_like(iterm)), "gyro_f": gyro_f, "dterm_f": dterm_f,
           "dterm_f2": dterm_f2, "prev_gyro": gyro_f, "sp1": sp1, "sp2": sp2, "sp": sp, "prev_sp": prev_sp,
           "sp_relax": sp_relax, "thr1": thr1, "thr2": thr2, "thr": thr_s, "p_yaw": p_yaw,
           "mix_range": rng, "air_on": torch.where(armed, air_on, torch.zeros_like(air_on))}
    return torch.where(a, motor, torch.zeros_like(motor)), new
