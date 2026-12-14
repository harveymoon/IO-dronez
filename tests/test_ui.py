"""The flight UI: telemetry round trip, pre-flight checks, the go hold and the review API."""

import json
import socket
import time
from pathlib import Path

import numpy as np

from air65.fly.live import preflight_checks
from air65.ui import telemetry as tm


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_frame_packet_round_trip():
    pkt = tm.encode_frame({"t": 1.5, "dets": np.array([[1.0, 2.0, 3.0]])}, b"\xff\xd8jpeg")
    kind, (head, jpg) = tm.decode(pkt)
    assert kind == "frame" and head["dets"] == [[1.0, 2.0, 3.0]] and jpg == b"\xff\xd8jpeg"


def test_publisher_and_commands():
    sp, cp = _free_port(), _free_port()
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", sp))
    rx.settimeout(2)
    pub = tm.Publisher(port=sp, fps=1000)
    pub.state({"phase": "race", "p": np.zeros(3)})
    assert tm.decode(rx.recvfrom(70000)[0]) == ("state", {"phase": "race", "p": [0.0, 0.0, 0.0]})
    pub.frame(np.zeros((480, 720, 3), np.uint8), {"t": 0.1})
    kind, (head, jpg) = tm.decode(rx.recvfrom(70000)[0])
    assert kind == "frame" and head["w"] == 720 and jpg[:2] == b"\xff\xd8"
    pub.close()
    rx.close()

    lis = tm.CommandListener(port=cp)
    tm.send_command("go", port=cp)
    tm.send_command("kill", port=cp)
    time.sleep(0.05)
    assert lis.poll() == ["go", "kill"]
    lis.close()


def _m(**kw):
    m = {"sim": True, "v_bat": 4.3, "video_fps": 60, "det_ms": 4.0, "corners": 12, "since_fix": 0.02,
         "sigma": 0.03, "pad_err": 0.02, "camera_note": "simulator", "overruns_recent": 0}
    m.update(kw)
    return m


def test_preflight_checks():
    assert all(c["ok"] for c in preflight_checks(_m()))
    bad = {c["id"] for c in preflight_checks(_m(corners=2, video_fps=20)) if not c["ok"]}
    assert bad == {"gates", "video"}
    real = preflight_checks(_m(sim=False, link_hz=100, lq=None, v_bat_seen=False, camera_note="placeholder model"))
    assert {c["id"] for c in real if not c["ok"]} == {"link", "battery", "camera"}


def test_review_api(tmp_path: Path):
    from air65.ui.server import list_flights, load_flight
    d = tmp_path / "2026-12-14_120000_x"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"created": "2026-12-14_120000", "label": "x", "sim": True,
                                             "course": "courses/oval-4.json", "summary": {"end": "landed", "laps": [2.0]}}))
    rows = ["t_s,t_ns,phase,armed,roll,pitch,yaw,thr,x,y,z,vx,vy,vz,sigma_m,next_gate,laps,v_bat,since_fix_s,overruns"]
    for i in range(50):
        ph = "ground" if i < 10 else "race"
        rows.append(f"{i * 0.01:.2f},{1000 + i * 10_000_000},{ph},1,0,0,0,0.5,0,0,-1,0,0,0,0.03,0,0,4.2,0.01,0")
    (d / "pilot.csv").write_text("\n".join(rows) + "\n")
    (d / "frames.csv").write_text("seq,t_ns,field,file_frame\n1,100001000,-1,0\n")
    (d / "detections.csv").write_text("t_arrival_s,n,ms,dets\n0.1,1,4.0,\"10.0,20.0,0\"\n")
    fl = list_flights(tmp_path)
    assert fl[0]["name"] == d.name and fl[0]["end"] == "landed"
    f = load_flight(d)
    json.dumps(f, default=tm._default)
    assert f["phases"] == [[0.0, "ground"], [0.1, "race"]]
    assert abs(f["frames"][0][0] - 0.1) < 1e-6 and f["course"]["name"] == "oval-4"


def test_pilot_holds_for_go():
    from air65.fly.pilot import Pilot
    from air65.course import Course
    import glob
    pol = sorted(glob.glob("runs/*curriculum-v1/policy_best.pt"))
    if not pol:
        return
    p = Pilot(Course.load("courses/oval-4.json"), pol[0])
    p.go = False
    p.start(0.0, 4.2)
    p.t_fix = 2.0
    for k in range(300):
        p.tick(k * 0.01, 4.2)
        p.t_fix = k * 0.01
    assert p.phase == "ground" and not p.armed
    p.go = True
    p.tick(3.01, 4.2)
    assert p.phase == "arming"
    p.abort(3.02)
    assert p.phase == "done" and p.reason == "abort"
