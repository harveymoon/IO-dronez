"""Evaluate a policy without exploration noise: gates per second, lap time, crash rate.

  python tools/eval_policy.py runs/<run>/policy_best.pt [--envs 2048] [--seconds 15]
"""
import argparse

import torch

from air65.course import Course
from air65.rl.ppo import ActorCritic
from air65.sim.env import EnvConfig, RaceEnv

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--course", default="courses/oval-4.json")
ap.add_argument("--envs", type=int, default=2048)
ap.add_argument("--seconds", type=float, default=15)
a = ap.parse_args()
course = Course.load(a.course)
env = RaceEnv(a.envs, course, cfg=EnvConfig(max_seconds=a.seconds + 5), device="cuda", compile=True, seed=123)
ac = ActorCritic().cuda()
ac.load_state_dict(torch.load(a.policy, map_location="cuda")["model"])
obs = env.obs()
alive = torch.ones(a.envs, dtype=torch.bool, device="cuda")
gates = torch.zeros(a.envs, device="cuda")
t_alive = torch.zeros(a.envs, device="cuda")
for _ in range(int(a.seconds * 100)):
    obs, rew, term, trunc, info = env.step(ac.act(obs, deterministic=True))
    gates += info["passed"].float() * alive
    t_alive += alive.float() * 0.01
    alive &= ~term
crashed = 1 - alive.float().mean().item()
rate = (gates.sum() / t_alive.sum()).item()
n_g = len(course.gates)
print(f"{a.envs} drones, {a.seconds:g} s each (first episode only): crashed {crashed:.1%}, "
      f"{rate:.2f} gates/s -> {n_g / rate:.2f} s per lap, median gates {gates.median().item():.0f}, "
      f"survivors' laps {(gates[alive] / n_g).mean().item():.1f}")
