import math

import pytest

torch = pytest.importorskip("torch")

from air65.sim import QuadSim  # noqa: E402
from air65.sim.betaflight import actual_rates  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sticks(n, roll=0.0, pitch=0.0, yaw=0.0, thr=0.0):
    return torch.tensor([[roll, pitch, yaw, thr]], device=DEV).repeat(n, 1)


def run(sim, st, seconds):
    for _ in range(int(round(seconds * 100))):
        sim.step(st)


def test_actual_rates_match_betaflight_formula():
    c, m, e = (torch.tensor(v) for v in (70.0, 670.0, 0.5))
    for x in (-1.0, -0.4, 0.0, 0.25, 1.0):
        s = torch.tensor(x)
        expof = abs(x) * (x ** 5 * 0.5 + x * 0.5)
        assert actual_rates(s, c, m, e).item() == pytest.approx(x * 70 + 600 * expof, abs=1e-3)
    assert actual_rates(torch.tensor(1.0), c, m, e).item() == pytest.approx(670.0)


def test_hover_holds_height():
    sim = QuadSim(4, device=DEV)
    sim.reset()
    run(sim, sticks(4, thr=sim.hover_throttle()), 1.0)
    assert abs(sim.pos[0, 2].item() + 1.0) < 0.1, sim.pos[0].tolist()
    assert sim.vel[0].norm().item() < 0.3
    assert not sim.crashed.any()


@pytest.mark.parametrize("axis,stick,check", [
    ("roll", 0.3, lambda s: s.pos[0, 1] > 0.02),    # roll right -> moves right (+y)
    ("pitch", 0.3, lambda s: s.pos[0, 0] > 0.02),   # stick forward -> moves forward (+x)
    ("yaw", 0.3, lambda s: s.euler()[0, 2] > 0.1),  # yaw right -> heading increases (75 deg/s for 0.15 s)
])
def test_stick_directions(axis, stick, check):
    sim = QuadSim(2, device=DEV)
    sim.reset()
    h = sim.hover_throttle()
    run(sim, sticks(2, thr=h, **{axis: stick}), 0.15)
    run(sim, sticks(2, thr=h), 0.25)
    assert check(sim), (sim.pos[0].tolist(), sim.euler()[0].tolist())


def test_rate_controller_tracks_setpoint():
    sim = QuadSim(2, device=DEV)
    sim.reset()
    run(sim, sticks(2, roll=0.5, thr=sim.hover_throttle()), 0.12)
    sp = sim.setpoint[0, 0].item()
    meas = math.degrees(sim.omega[0, 0].item())
    assert sp > 100 and abs(meas - sp) / sp < 0.15, (sp, meas)


def test_stick_delay_shifts_response():
    sim = QuadSim(2, device=DEV)
    sim.reset(delay_ms=torch.tensor([0.0, 40.0], device=DEV))
    st = sticks(2, roll=0.6, thr=sim.hover_throttle())
    sim.step(st)
    sim.step(st)  # 20 ms
    p = sim.omega[:, 0]
    assert p[0] > 0.5 and abs(p[1]) < 0.05, p.tolist()


def test_battery_sags_and_full_throttle_climbs():
    sim = QuadSim(2, device=DEV)
    sim.reset()
    run(sim, sticks(2, thr=1.0), 0.5)
    assert sim.pos[0, 2].item() < -1.5  # climbed
    assert sim.v_bat[0].item() < sim.p.v_full - 0.3
    assert sim.current[0].item() > 3


def test_crash_on_hard_floor_hit():
    sim = QuadSim(2, device=DEV)
    sim.reset(vel=torch.tensor([0.0, 0.0, 3.0]))
    run(sim, sticks(2, thr=0.0), 0.5)
    assert sim.crashed.all()


def test_disarmed_motors_off():
    sim = QuadSim(2, device=DEV)
    sim.reset(armed=False, pos=torch.tensor([0.0, 0.0, -0.001]))
    run(sim, sticks(2, thr=1.0), 0.2)
    assert sim.motor_w.abs().max().item() == 0


def test_compiled_matches_eager():
    if DEV != "cuda":
        pytest.skip("compile check runs on the GPU")
    pytest.importorskip("triton")
    from air65.sim import DroneParams
    p = DroneParams().with_(gyro_noise_dps=0.0)
    sims = [QuadSim(64, p, device=DEV, compile=c) for c in (False, True)]
    st = sticks(64, roll=0.4, pitch=-0.2, yaw=0.3, thr=0.6)
    for sim in sims:
        sim.reset(delay_ms=torch.linspace(0, 50, 64, device=DEV))
        run(sim, st, 0.3)
    for key in ("pos", "vel", "quat", "omega", "v_bat"):
        assert torch.allclose(sims[0].s[key], sims[1].s[key], atol=1e-3, rtol=1e-3), key


def test_controller_details():
    from air65.sim import betaflight as bf
    from air65.sim import DroneParams
    p = DroneParams()
    c = bf.ControllerConsts.from_params(p, DEV)
    s = bf.init_state(2, DEV)
    armed = torch.ones(2, dtype=torch.bool, device=DEV)
    gyro = torch.zeros(2, 3, device=DEV)
    # throttle below min_check and full roll: airmode keeps every motor in range, iterm held at 0
    st = torch.tensor([[1.0, 0, 0, 0.04], [1.0, 0, 0, 0.04]], device=DEV)
    for _ in range(200):
        motor, new = bf.pid_step(s, st, gyro, armed, c)
        s = {**s, **new}
    assert s["thr"].abs().max() < 1e-6                 # deadzone
    assert (motor >= p.motor_idle - 1e-6).all() and (motor <= 1 + 1e-6).all()
    assert motor.max() - motor.min() > 0.5             # airmode still gives roll authority
    assert s["iterm"].abs().max() == 0                 # not active below 25 % throttle
    # past 25 % throttle airmode activates and I builds (small stick: a saturated mix would
    # stop I on purpose, Betaflight's windup limit; and iterm relax holds it while the stick moves)
    st[:, 0], st[:, 3] = 0.2, 0.5
    for _ in range(400):
        motor, new = bf.pid_step(s, st, gyro, armed, c)
        s = {**s, **new}
    assert s["air_on"].min() == 1 and s["iterm"][:, 0].abs().min() > 0
