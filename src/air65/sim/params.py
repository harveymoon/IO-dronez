"""Air65 model parameters. Every number here is a first guess, to be replaced by system ID
(stage 6: blackbox logs + IR-dot paths) and by the drone's own Betaflight `diff all`.

Frames: world is NED-like with z down (floor at z = 0, altitude = -z); body is FRD
(x forward, y right, z down). Rates: p = roll (+ right wing down), q = pitch (+ nose up),
r = yaw (+ nose right).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace


@dataclass(frozen=True)
class Rates:
    """Betaflight "Actual" rates, per axis (roll, pitch, yaw). Betaflight 4.3+ defaults."""
    center_dps: tuple[float, float, float] = (70.0, 70.0, 70.0)
    max_dps: tuple[float, float, float] = (670.0, 670.0, 670.0)
    expo: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Pids:
    """Betaflight gains as typed in the configurator (roll, pitch, yaw). 4.4 defaults until the
    Air65's own dump is read."""
    p: tuple[float, float, float] = (45.0, 47.0, 45.0)
    i: tuple[float, float, float] = (80.0, 84.0, 80.0)
    d: tuple[float, float, float] = (30.0, 34.0, 0.0)
    f: tuple[float, float, float] = (120.0, 125.0, 120.0)
    pidsum_limit: float = 500.0
    pidsum_limit_yaw: float = 400.0
    iterm_limit: float = 400.0


@dataclass(frozen=True)
class DroneParams:
    # body
    mass_kg: float = 0.027                       # Air65 + 1S pack (Saqoosha: about 27 g)
    inertia: tuple[float, float, float] = (1.4e-5, 1.4e-5, 2.2e-5)   # kg m^2, guess
    arm_m: float = 0.023                         # motor offset along x and y (65 mm diagonal)
    props_out: bool = True                       # BETAFPV whoops usually run props out
    # motors and props
    thrust_max_n: float = 0.22                   # per motor at full output and v_ref
    thrust_lin: float = 0.0                      # 0 = thrust ~ speed^2, 1 = linear in speed
    torque_per_thrust_m: float = 0.004           # yaw reaction torque / thrust
    motor_tau_up_s: float = 0.015
    motor_tau_down_s: float = 0.025
    motor_idle: float = 0.055                    # Betaflight dshot idle as a fraction
    v_ref: float = 4.0                           # voltage at which thrust_max_n holds
    # battery
    v_full: float = 4.25
    v_empty: float = 3.5
    capacity_mah: float = 300.0
    r_internal_ohm: float = 0.09
    prop_disk_m2: float = 7.5e-4                 # 31 mm props
    prop_efficiency: float = 0.25                # electrical -> ideal induced power
    # aerodynamics
    drag_lin: tuple[float, float, float] = (0.035, 0.035, 0.02)   # N per m/s, body axes
    drag_quad: float = 0.004                     # N per (m/s)^2
    # flight controller
    rates: Rates = field(default_factory=Rates)
    pids: Pids = field(default_factory=Pids)
    pid_hz: float = 2000.0                       # sim step; Betaflight runs 4-8 kHz
    gyro_lpf_hz: float = 250.0
    dterm_lpf_hz: float = 100.0
    rc_smooth_hz: float = 35.0                   # setpoint smoothing for a 100 Hz stick stream
    gyro_noise_dps: float = 2.0
    # world
    gravity: float = 9.81
    air_density: float = 1.2

    def with_(self, **kw) -> "DroneParams":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = v.__dict__ if hasattr(v, "__dataclass_fields__") else v
        return out
