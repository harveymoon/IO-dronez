import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from air65.course import oval_course  # noqa: E402
from air65.fly.pilot import GateProgress, Pilot  # noqa: E402


def test_gate_progress_counts_in_order_only():
    c = oval_course()
    g = GateProgress(c)
    gate0 = np.array(c.gates[0].position)
    n0 = np.array([1.0, 0, 0])                          # gate 0 faces +x
    g.update(gate0 - 0.3 * n0)
    assert g.update(gate0 + 0.3 * n0) and g.next == 1
    assert not g.update(gate0 - 0.3 * n0)              # backwards through gate 0: nothing
    # passing outside the opening (plus margin) does not count
    g2 = GateProgress(c)
    off = np.array([0, 0.5, 0])
    g2.update(gate0 - 0.3 * n0 + off)
    assert not g2.update(gate0 + 0.3 * n0 + off)


def test_rate_to_stick_inverts_the_rate_curve():
    p = Pilot.__new__(Pilot)
    from air65.sim.params import DroneParams
    p.p = DroneParams()
    rc = p.p.rates
    for s in (-1.0, -0.5, -0.05, 0.0, 0.3, 0.9):
        rate = s * rc.center_dps[0] + max(rc.max_dps[0] - rc.center_dps[0], 0) * abs(s) * s
        assert abs(p._rate_to_stick(math.radians(rate), 0) - s) < 1e-9


def test_pilot_waits_for_a_fix_then_arms_at_zero_throttle(tmp_path):
    ck = tmp_path / "policy.pt"
    from air65.rl.ppo import ActorCritic
    torch.save({"model": ActorCritic().state_dict()}, ck)
    c = oval_course()
    pil = Pilot(c, str(ck))
    pil.start(0.0, 4.2)
    for k in range(1, 200):                             # 2 s with no camera fix: stays on the ground
        sticks, armed = pil.tick(k / 100, 4.2)
        assert not armed and sticks[3] == 0
    uv, vis = pil.cam.project(pil.est.corners, pil.est.x.p, pil.est.x.R)
    det = np.column_stack([uv[vis], np.zeros(vis.sum())])
    phases = []
    for k in range(200, 300):
        pil.frame(k / 100, det)
        sticks, armed = pil.tick(k / 100, 4.2)
        phases.append((pil.phase, armed, sticks[3]))
    first_armed = next(p for p in phases if p[1])
    assert first_armed[0] == "arming" and first_armed[2] == 0.0
    assert any(p[0] == "takeoff" and p[2] > 0.1 for p in phases)
