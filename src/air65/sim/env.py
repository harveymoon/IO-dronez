"""Racing environment for RL: N Air65s on one course, all on the GPU.

Observation (105 values, all in the drone's body frame where it matters), close in spirit to
Saqoosha's 115: attitude (rotation matrix, 9), body velocity (3), body rates (3), the next two
gates' inner corners relative to the drone (2 x 4 x 3 = 24), height above the floor (1),
battery voltage (1), and the last 16 stick commands (64). Pose-derived values get noise that
stands in for the vision estimator's errors.

Action: 4 values in [-1, 1] -> roll, pitch, yaw sticks and throttle (mapped to 0..1).

Every episode samples its own stick delay, thrust scale, mass, battery charge and gate
offsets, the mismatches Saqoosha met on the day.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..course import Course
from .gates import GateTracker
from .params import DroneParams
from .quad import QuadSim, euler_to_quat, quat_to_mat

N_HIST = 16
OBS_DIM = 9 + 3 + 3 + 24 + 1 + 1 + 4 * N_HIST


@dataclass
class EnvConfig:
    # randomisation
    delay_ms: tuple[float, float] = (15.0, 45.0)
    thrust_scale: tuple[float, float] = (0.9, 1.1)
    mass_scale: tuple[float, float] = (0.92, 1.08)
    v_oc: tuple[float, float] = (3.75, 4.25)
    gate_jitter_m: float = 0.10
    obs_pos_noise_m: float = 0.03
    obs_vel_noise: float = 0.10
    obs_att_noise_deg: float = 1.5
    # slowly varying errors, like the estimator's (Ornstein-Uhlenbeck: sigma, time constant)
    obs_bias_pos_m: float = 0.05
    obs_bias_vel: float = 0.25
    obs_bias_att_deg: float = 2.0
    obs_bias_tau_s: float = 0.5
    # spawning in front of a random gate
    spawn_dist_m: tuple[float, float] = (0.8, 2.5)
    spawn_lateral_m: float = 0.5
    spawn_speed: tuple[float, float] = (0.0, 2.0)
    spawn_tilt_deg: float = 10.0
    spawn_yaw_deg: float = 20.0
    # episode
    max_seconds: float = 15.0
    room_margin_m: float = 2.0
    ceiling_m: float = 3.0
    # reward
    k_progress: float = 1.0
    gate_bonus: float = 2.0
    centre_bonus: float = 1.0       # extra gate bonus fraction for a dead-centre pass (margin for estimate error)
    crash_penalty: float = 5.0
    k_smooth: float = 0.02
    k_rate: float = 0.0005
    speed_cap: float = 0.0          # m/s; > 0 penalises going faster (curriculum knob)
    k_speed: float = 0.1


class RaceEnv:
    def __init__(self, n: int, course: Course, params: DroneParams | None = None, cfg: EnvConfig | None = None,
                 device: str = "cuda", compile: bool = True, seed: int = 0) -> None:
        self.n, self.course, self.cfg = n, course, cfg or EnvConfig()
        self.device = torch.device(device)
        self.sim = QuadSim(n, params, device=device, compile=compile, seed=seed)
        self.p = self.sim.p
        self.gates = GateTracker(course, n, self.device)
        self.bias = torch.zeros(n, 9, device=self.device)        # pos (3), vel (3), att (3) observation bias
        self._bias_sig = torch.tensor([self.cfg.obs_bias_pos_m] * 3 + [self.cfg.obs_bias_vel] * 3
                                      + [math.radians(self.cfg.obs_bias_att_deg)] * 3, device=self.device)
        c = torch.as_tensor(course.arrays()["centre"], device=self.device)
        m = self.cfg.room_margin_m
        self.room_lo = torch.stack([c[:, 0].min() - m, c[:, 1].min() - m, torch.tensor(-self.cfg.ceiling_m, device=self.device)])
        self.room_hi = torch.stack([c[:, 0].max() + m, c[:, 1].max() + m, torch.tensor(0.05, device=self.device)])
        self.act_hist = torch.zeros(n, N_HIST, 4, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.max_steps = int(self.cfg.max_seconds * 100)
        # episode stats
        self.ep_return = torch.zeros(n, device=self.device)
        self.done_stats: list[dict] = []
        self.reset()

    # ---- helpers -------------------------------------------------------------------------------

    def _u(self, k: int, lo_hi, *shape) -> torch.Tensor:
        lo, hi = lo_hi
        return lo + (hi - lo) * torch.rand(k, *shape, device=self.device)

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        cfg, dev = self.cfg, self.device
        m = torch.ones(self.n, dtype=torch.bool, device=dev) if mask is None else mask
        k = int(m.sum())
        if k == 0:
            return self.obs()
        g = torch.randint(0, self.gates.g, (k,), device=dev)
        self.gates.reset(m, next_gate=g, jitter_m=cfg.gate_jitter_m)
        centre = self.gates.centre[m][torch.arange(k, device=dev), g]          # (k, 3)
        normal, right = self.gates.normal[g], self.gates.right[g]
        dist = self._u(k, cfg.spawn_dist_m)[:, None]
        pos = centre - normal * dist + right * (torch.rand(k, 1, device=dev) * 2 - 1) * cfg.spawn_lateral_m
        pos[:, 2] += (torch.rand(k, device=dev) * 2 - 1) * 0.3
        pos[:, 2] = pos[:, 2].clamp(max=-0.2)
        heading = torch.atan2(normal[:, 1], normal[:, 0]) + torch.deg2rad((torch.rand(k, device=dev) * 2 - 1) * cfg.spawn_yaw_deg)
        tilt = math.radians(cfg.spawn_tilt_deg)
        quat = euler_to_quat((torch.rand(k, device=dev) * 2 - 1) * tilt, (torch.rand(k, device=dev) * 2 - 1) * tilt, heading)
        vel = normal * self._u(k, cfg.spawn_speed)[:, None]
        self.sim.reset(m, pos=pos, vel=vel, quat=quat,
                       delay_ms=self._u(k, cfg.delay_ms), v_oc=self._u(k, cfg.v_oc),
                       thrust_scale=self._u(k, cfg.thrust_scale),
                       mass_kg=self.p.mass_kg * self._u(k, cfg.mass_scale))
        h = self.sim.hover_throttle()
        self.act_hist[m] = 0
        self.act_hist[m, :, 3] = 2 * h - 1
        self.steps[m] = 0
        self.ep_return[m] = 0
        self.bias[m] = torch.randn(k, 9, device=dev) * self._bias_sig
        return self.obs()

    def obs(self) -> torch.Tensor:
        cfg, s, dev = self.cfg, self.sim.s, self.device
        n = self.n
        pos = s["pos"] + torch.randn(n, 3, device=dev) * cfg.obs_pos_noise_m + self.bias[:, 0:3]
        R = quat_to_mat(s["quat"])
        d = torch.randn(n, 3, device=dev) * math.radians(cfg.obs_att_noise_deg) + self.bias[:, 6:9]  # small-angle
        skew = torch.zeros(n, 3, 3, device=dev)
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -d[:, 2], d[:, 1], -d[:, 0]
        skew = skew - skew.transpose(1, 2)
        Rn = R @ (torch.eye(3, device=dev) + skew)
        Rt = Rn.transpose(1, 2)
        v_body = (Rt @ (s["vel"] + self.bias[:, 3:6])[:, :, None])[:, :, 0] + torch.randn(n, 3, device=dev) * cfg.obs_vel_noise
        omega = s["gyro"] * (math.pi / 180) / 10.0
        corners = torch.stack([self.gates.next_gate_corners(0)[:, :4], self.gates.next_gate_corners(1)[:, :4]], 1)
        rel = corners.reshape(n, 8, 3) - pos[:, None, :]
        rel_body = (Rt[:, None] @ rel[..., None])[..., 0] / 3.0                    # (n, 8, 3), ~unit scale
        height = (-pos[:, 2:3]) / 2.0
        vbat = (s["v_bat"][:, None] - 3.9) / 0.3
        return torch.cat([Rn.reshape(n, 9), v_body / 5.0, omega, rel_body.reshape(n, 24), height, vbat,
                          self.act_hist.reshape(n, -1)], 1)

    # ---- step ----------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        """Returns obs, reward, terminated, truncated, info. Finished drones are reset in place;
        info["final_obs"] holds their last observation (for bootstrapping truncated episodes)."""
        cfg, s = self.cfg, self.sim.s
        a = action.clamp(-1, 1)
        sticks = torch.cat([a[:, :3], (a[:, 3:4] + 1) / 2], 1)
        prev_pos = s["pos"].clone()
        target = self.gates.next_gate_centre(0)
        d_before = (prev_pos - target).norm(dim=1)

        self.sim.step(sticks)
        s = self.sim.s
        pos = s["pos"]
        passed, hit = self.gates.update(prev_pos, pos)
        progress = d_before - (pos - target).norm(dim=1)

        smooth = (a - self.act_hist[:, 0]).pow(2).sum(1)
        rate = s["omega"].pow(2).sum(1)
        bonus = cfg.gate_bonus * passed.float() * (1 + cfg.centre_bonus * (1 - self.gates.pass_offset.clamp(0, 1) ** 2))
        reward = cfg.k_progress * progress + bonus - cfg.k_smooth * smooth - cfg.k_rate * rate
        # the observation errors drift on
        a_ = math.exp(-1 / (100 * cfg.obs_bias_tau_s))
        self.bias = self.bias * a_ + math.sqrt(1 - a_ * a_) * torch.randn_like(self.bias) * self._bias_sig
        if cfg.speed_cap > 0:
            reward = reward - cfg.k_speed * (s["vel"].norm(dim=1) - cfg.speed_cap).clamp(min=0)

        out = ((pos < self.room_lo) | (pos > self.room_hi)).any(1)
        terminated = s["crashed"] | hit | out
        reward = reward - cfg.crash_penalty * terminated.float()
        self.steps += 1
        truncated = (self.steps >= self.max_steps) & ~terminated

        self.act_hist = torch.cat([a[:, None], self.act_hist[:, :-1]], 1)
        self.ep_return += reward
        done = terminated | truncated
        info = {"passed": passed, "hit": hit, "out": out, "floor": s["crashed"]}
        if done.any():
            info["final_obs"] = self.obs()
            self.done_stats.append({
                "n": int(done.sum()), "return": float(self.ep_return[done].mean()),
                "gates": float(self.gates.passed[done].float().mean()),
                "seconds": float(self.steps[done].float().mean() / 100),
                "crash_frac": float(terminated[done].float().mean()),
            })
            self.reset(done)
        return self.obs(), reward, terminated, truncated, info
