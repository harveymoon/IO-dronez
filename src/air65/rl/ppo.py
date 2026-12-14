"""PPO for the racing environment, everything on the GPU.

  python -m air65.rl.ppo --course courses/oval-4.json --envs 16384 --iters 300

Checkpoints and a metrics CSV go to runs/<date>_<label>/. The policy is a small MLP with running
observation normalisation; the actor's mean goes through tanh so actions stay in [-1, 1].
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from ..course import Course
from ..sim.env import OBS_DIM, EnvConfig, RaceEnv


class RunningNorm(nn.Module):
    def __init__(self, dim: int, clip: float = 5.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-self.clip, self.clip)


def mlp(i: int, sizes: list[int], o: int) -> nn.Sequential:
    layers, d = [], i
    for h in sizes:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 4, hidden=(256, 256, 128), min_std: float = 0.05) -> None:
        super().__init__()
        self.min_log_std = math.log(min_std)
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, list(hidden), act_dim)
        self.critic = mlp(obs_dim, list(hidden), 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

    def dist(self, obs: torch.Tensor):
        mean = torch.tanh(self.actor(self.norm(obs)))
        std = self.log_std.clamp(min=self.min_log_std).exp()   # floor keeps it exploring
        return torch.distributions.Normal(mean, std.expand_as(mean))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(obs))[:, 0]

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        d = self.dist(obs)
        return d.mean if deterministic else d.sample()


def train(a) -> Path:
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    course = Course.load(a.course)
    stages = [float(x) for x in a.curriculum.split(",")] if a.curriculum else [a.speed_cap]
    stage, stage_start = 0, 1
    cfg = EnvConfig(speed_cap=stages[0], crash_penalty=a.crash_penalty)
    env = RaceEnv(a.envs, course, cfg=cfg, device="cuda", compile=not a.no_compile, seed=a.seed)
    ac = ActorCritic(min_std=a.min_std).to(dev)
    if a.init:
        ac.load_state_dict(torch.load(a.init, map_location=dev)["model"])
        print(f"initialised from {a.init}")
    best_score = -1.0
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr)
    out = Path(a.runs) / f"{datetime.now():%Y-%m-%d_%H%M%S}{'_' + a.label if a.label else ''}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "env": asdict(cfg), "drone": env.p.as_dict(),
                                                 "course": json.loads(course.to_json())}, indent=2, default=str))
    metrics = open(out / "metrics.csv", "w", newline="")
    mw = csv.writer(metrics)
    mw.writerow(["iter", "samples", "sec", "reward", "ep_return", "gates_per_ep", "ep_seconds", "crash_frac",
                 "gates_per_s", "v_loss", "kl", "lr", "std", "speed_cap"])

    T, N = a.horizon, a.envs
    obs_b = torch.zeros(T, N, OBS_DIM, device=dev)
    act_b = torch.zeros(T, N, 4, device=dev)
    logp_b = torch.zeros(T, N, device=dev)
    rew_b = torch.zeros(T, N, device=dev)
    done_b = torch.zeros(T, N, device=dev)
    val_b = torch.zeros(T, N, device=dev)
    obs = env.obs()
    t0 = time.time()
    samples = 0
    for it in range(1, a.iters + 1):
        env.done_stats.clear()
        gates_passed = 0
        with torch.no_grad():
            for t in range(T):
                ac.norm.update(obs)
                d = ac.dist(obs)
                act = d.sample()
                obs_b[t], act_b[t], logp_b[t] = obs, act, d.log_prob(act).sum(1)
                val_b[t] = ac.value(obs)
                obs, rew, term, trunc, info = env.step(act)
                if trunc.any():  # bootstrap time-limit ends with the value of the last state
                    rew = rew + a.gamma * torch.where(trunc, ac.value(info["final_obs"]), torch.zeros_like(rew))
                rew_b[t], done_b[t] = rew, (term | trunc).float()
                gates_passed += int(info["passed"].sum())
            last_val = ac.value(obs)
            adv = torch.zeros_like(rew_b)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = last_val if t == T - 1 else val_b[t + 1]
                delta = rew_b[t] + a.gamma * nv * (1 - done_b[t]) - val_b[t]
                gae = delta + a.gamma * a.lam * (1 - done_b[t]) * gae
                adv[t] = gae
            ret = adv + val_b
        samples += T * N

        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        b_obs, b_act, b_logp, b_adv, b_ret = flat(obs_b), flat(act_b), flat(logp_b), flat(adv), flat(ret)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        mb = T * N // a.minibatches
        kls, vls = [], []
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=dev)
            for i in range(a.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                d = ac.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(1)
                ratio = (logp - b_logp[idx]).exp()
                pg = -torch.min(ratio * b_adv[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * b_adv[idx]).mean()
                v_loss = (ac.value(b_obs[idx]) - b_ret[idx]).pow(2).mean()
                ent = d.entropy().sum(1).mean()
                loss = pg + a.vf_coef * v_loss - a.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (b_logp[idx] - logp).mean().item()
                kls.append(kl)
                vls.append(v_loss.item())
            # adaptive learning rate on KL
            mkl = sum(kls[-a.minibatches:]) / a.minibatches
            for g in opt.param_groups:
                if mkl > a.target_kl * 2:
                    g["lr"] = max(g["lr"] / 1.5, 1e-5)
                elif mkl < a.target_kl / 2:
                    g["lr"] = min(g["lr"] * 1.5, 1e-3)

        st = env.done_stats
        tot = sum(x["n"] for x in st) or 1
        avg = lambda k: sum(x[k] * x["n"] for x in st) / tot if st else float("nan")
        sec = time.time() - t0
        row = [it, samples, round(sec, 1), round(rew_b.mean().item(), 4), round(avg("return"), 3),
               round(avg("gates"), 3), round(avg("seconds"), 2), round(avg("crash_frac"), 3),
               round(gates_passed / (T * N * 0.01), 4), round(sum(vls) / len(vls), 4),
               round(sum(kls) / len(kls), 5), opt.param_groups[0]["lr"], round(ac.log_std.exp().mean().item(), 3),
               cfg.speed_cap]
        mw.writerow(row)
        metrics.flush()
        if it % a.print_every == 0 or it == 1:
            print(f"it {it:4d}  {samples / 1e6:7.1f}M  {sec:6.0f}s  ep_ret {row[4]:7.2f}  gates/ep {row[5]:5.2f}  "
                  f"ep {row[6]:5.2f}s  crash {row[7]:.2f}  gates/s/drone {row[8]:.3f}  kl {row[10]:.4f}  std {row[12]}"
                  f"  cap {cfg.speed_cap:g}", flush=True)
        # best policy: gate rate discounted by crashes, at the final (uncapped) stage or the last one
        crash = row[7] if row[7] == row[7] else 1.0
        score = row[8] * (1 - crash)
        if stage == len(stages) - 1 and score > best_score:
            best_score = score
            torch.save({"model": ac.state_dict(), "iter": it, "samples": samples, "score": score}, out / "policy_best.pt")
        # speed curriculum: move on once the current cap is flown without many crashes
        # (and only once it passes gates: hovering safely must not count as mastering a stage)
        if (stage < len(stages) - 1 and it - stage_start >= a.stage_min_iters and crash < a.stage_crash
                and row[8] >= a.stage_gate_rate):
            stage, stage_start = stage + 1, it
            cfg.speed_cap = stages[stage]
            print(f"--- curriculum: speed cap {cfg.speed_cap:g} m/s from iter {it}", flush=True)
        if it % a.save_every == 0 or it == a.iters:
            torch.save({"model": ac.state_dict(), "iter": it, "samples": samples}, out / f"policy_{it:05d}.pt")
            torch.save({"model": ac.state_dict(), "iter": it, "samples": samples}, out / "policy_last.pt")
    metrics.close()
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--course", default="courses/oval-4.json")
    p.add_argument("--envs", type=int, default=16384)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--target-kl", type=float, default=0.01)
    p.add_argument("--speed-cap", type=float, default=0.0, help="fixed speed cap (m/s) when --curriculum is empty")
    p.add_argument("--curriculum", default="2.5,3.5,4.5,6,0",
                   help="speed caps in m/s, one stage each; 0 = no cap. Empty: use --speed-cap")
    p.add_argument("--stage-min-iters", type=int, default=100)
    p.add_argument("--stage-crash", type=float, default=0.35, help="advance when the crash fraction is below this")
    p.add_argument("--init", help="start from this checkpoint (fine-tuning)")
    p.add_argument("--stage-gate-rate", type=float, default=0.4, help="... and gates per second per drone above this")
    p.add_argument("--crash-penalty", type=float, default=10.0)
    p.add_argument("--min-std", type=float, default=0.05)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", default="runs")
    p.add_argument("--label", default="")
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    a = p.parse_args(argv)
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW(f"Air65 PPO {a.label}".strip())
    out = train(a)
    print("saved", out)


if __name__ == "__main__":
    main()
