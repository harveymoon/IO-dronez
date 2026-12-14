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
    """Betaflight gains as typed in the configurator (roll, pitch, yaw), plus the PID-loop
    features the sim models. Defaults: BETAFPV's stock Air65 Freestyle CLI (BF 4.5.0, target
    BETAFPVG473, 2024-05). The Racing profile is `Pids.air65_racing()`. Confirm with the drone's
    own `diff all`: BETAFPV changed motors and FC in Jan 2025."""
    p: tuple[float, float, float] = (67.0, 77.0, 67.0)
    i: tuple[float, float, float] = (119.0, 138.0, 119.0)
    d: tuple[float, float, float] = (44.0, 50.0, 0.0)
    f: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pidsum_limit: float = 500.0
    pidsum_limit_yaw: float = 400.0
    iterm_limit: float = 400.0
    tpa_rate: float = 0.55            # tpa_rate 55
    tpa_breakpoint: float = 0.35      # tpa_breakpoint 1350
    tpa_on_p: bool = True             # tpa_mode PD (Racing: D only)
    iterm_relax_hz: float = 15.0      # iterm_relax RP, SETPOINT, cutoff 15
    iterm_relax_dps: float = 40.0     # ITERM_RELAX_SETPOINT_THRESHOLD
    iterm_windup: float = 0.85        # iterm_windup 85
    yaw_lowpass_hz: float = 100.0
    airmode_activate: float = 0.25    # airmode_start_throttle_percent 25

    @classmethod
    def air65_racing(cls) -> "Pids":
        return cls(p=(61.0, 71.0, 61.0), i=(87.0, 101.0, 87.0), d=(44.0, 60.0, 0.0), tpa_rate=0.60, tpa_on_p=False)


@dataclass(frozen=True)
class DroneParams:
    # body
    mass_kg: float = 0.0256                      # 17.3 g drone + 8.3 g LAVA 300 mAh (+ receiver/dot later)
    inertia: tuple[float, float, float] = (1.4e-5, 1.4e-5, 2.2e-5)   # kg m^2, guess
    arm_m: float = 0.023                         # motor offset along x and y (65 mm diagonal)
    camera_tilt_deg: float = 30.0                # up from the body x axis (canopy adjusts 25-50 deg)
    props_out: bool = True                       # = Betaflight yaw_motors_reversed ON (Air65 stock)
    # motors and props
    thrust_max_n: float = 0.22                   # per motor at full output and v_ref
    thrust_lin: float = 0.0                      # 0 = thrust ~ speed^2 (thrust_linear is 0 in stock)
    torque_per_thrust_m: float = 0.004           # yaw reaction torque / thrust
    motor_tau_up_s: float = 0.015
    motor_tau_down_s: float = 0.025
    motor_idle: float = 0.055                    # Betaflight dshot idle as a fraction
    v_ref: float = 4.0                           # voltage at which thrust_max_n holds
    # battery
    v_full: float = 4.35                         # LiHV; stock vbat_max_cell_voltage 440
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
    pid_hz: float = 2000.0                       # sim step; the real PID loop runs at about 4 kHz
    gyro_lpf_hz: float = 500.0                   # stock: LPF1 off, LPF2 PT1 500 Hz (notches not modelled)
    dterm_dyn_min_hz: float = 75.0               # dterm_lpf1_dyn_min/max_hz, expo 5
    dterm_dyn_max_hz: float = 150.0
    dterm_dyn_expo: float = 5.0
    dterm_lpf2_hz: float = 150.0
    rx_hz: float = 100.0                         # stick packets a second (RC smoothing follows it)
    rc_smoothing_factor: float = 30.0            # rc_smoothing_auto_factor_rpy
    throttle_mincheck: float = 0.05              # min_check 1050: the bottom 5 % of throttle is 0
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
