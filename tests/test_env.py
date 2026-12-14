import pytest

torch = pytest.importorskip("torch")

from air65.course import oval_course  # noqa: E402
from air65.sim.env import OBS_DIM, RaceEnv  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_env_shapes_and_auto_reset():
    env = RaceEnv(64, oval_course(), device=DEV, compile=False)
    obs = env.obs()
    assert obs.shape == (64, OBS_DIM) and torch.isfinite(obs).all()
    # throttle cut: everyone falls and crashes or lands; episodes end and restart
    act = torch.zeros(64, 4, device=DEV)
    act[:, 3] = -1
    ended = 0
    for _ in range(300):
        obs, rew, term, trunc, info = env.step(act)
        ended += int(term.sum())
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
    assert ended > 0
    assert env.done_stats and env.done_stats[0]["crash_frac"] > 0


def test_flying_straight_through_the_gate_scores():
    env = RaceEnv(8, oval_course(), device=DEV, compile=False)
    cfg = env.cfg
    cfg.gate_jitter_m = 0.0
    env.reset()
    # place every drone 0.5 m in front of gate 0, level, coasting through it at 3 m/s (drag slows it)
    g = env.course.gates[0]
    c = torch.tensor(g.position, device=DEV)
    m = torch.ones(8, dtype=torch.bool, device=DEV)
    env.gates.reset(m, next_gate=0)
    env.sim.reset(m, pos=c - torch.tensor([0.5, 0, 0], device=DEV), vel=torch.tensor([3.0, 0, 0], device=DEV),
                  delay_ms=20.0)
    act = torch.zeros(8, 4, device=DEV)
    act[:, 3] = 2 * env.sim.hover_throttle() - 1
    total = torch.zeros(8, device=DEV)
    passed = torch.zeros(8, dtype=torch.bool, device=DEV)
    for _ in range(80):
        obs, rew, term, trunc, info = env.step(act)
        total += rew
        passed |= info["passed"]
    assert passed.all()
    assert (total > cfg.gate_bonus).all()
