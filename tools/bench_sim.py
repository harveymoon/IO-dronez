"""Simulator throughput on the GPU: drone-seconds simulated per wall-clock second."""
import sys
import time

import torch

from air65.sim import QuadSim

for n in [int(a) for a in sys.argv[1:] if a.isdigit()] or [1024, 16384, 65536]:
    sim = QuadSim(n, device="cuda", compile="--compile" in sys.argv)
    sim.reset()
    st = torch.zeros(n, 4, device="cuda")
    st[:, 3] = sim.hover_throttle()
    for _ in range(5):
        sim.step(st)
    torch.cuda.synchronize()
    t0, steps = time.perf_counter(), 50
    for _ in range(steps):
        sim.step(st)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"N={n:6d}: {steps / dt:6.1f} control steps/s, {n * steps * 0.01 / dt:10.0f} drone-seconds/s, "
          f"{n * steps / dt / 1e6:6.2f} M env-steps/s")
