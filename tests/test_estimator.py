import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from air65.course import oval_course  # noqa: E402
from air65.estimator.camera import CameraModel  # noqa: E402
from air65.estimator.eskf import EstimatorConfig, GateEstimator, so3_exp  # noqa: E402
from air65.estimator.simtest import DetectorNoise, fly, run  # noqa: E402


def test_camera_looks_forward_and_up():
    cam = CameraModel(tilt_deg=30)
    # a point straight ahead along the tilted axis lands in the image centre
    t = math.radians(30)
    uv, vis = cam.project(np.array([[math.cos(t) * 2 + 0.015, 0, -math.sin(t) * 2 - 0.005]]), np.zeros(3), np.eye(3))
    assert vis[0] and np.allclose(uv[0], [cam.cx, cam.cy], atol=1e-6)
    # right of the drone -> right in the image; above -> up in the image
    uv, _ = cam.project(np.array([[2, 0.3, -1.15], [2, 0, -1.6]]), np.zeros(3), np.eye(3))
    assert uv[0, 0] > cam.cx and uv[1, 1] < cam.cy
    # behind: not visible
    _, vis = cam.project(np.array([[-2, 0, 0]]), np.zeros(3), np.eye(3))
    assert not vis[0]


def test_static_view_converges_from_offset():
    c = oval_course()
    corners = np.array([c.corners_world(g) for g in c.gates])
    cam = CameraModel()
    true_p = np.array([-1.0, -1.0, -0.9])                       # 1 m behind gate 0, looking at it
    R = so3_exp(np.array([0, math.radians(-30), 0]))           # nose down so the camera sees it level
    est = GateEstimator(corners, cam)
    est.init(0.0, true_p + [0.05, -0.04, 0.03], R)
    uv, vis = cam.project(corners.reshape(-1, 3), true_p, R)
    det = np.column_stack([uv[vis], (np.arange(len(uv)) % 8)[vis]])
    hover = 0.0
    for k in range(1, 30):
        t = k * 0.01
        est.x.v[:] = 0                                          # held still; frames pull p back
        est.step(t, [0, 0, 0, hover], 4.2)
        est.frame(t + est.cfg.video_delay_s - 0.005, det)
    assert np.linalg.norm(est.x.p - true_p) < 0.1


def test_tracks_a_simulated_flight():
    c = oval_course()
    tr = fly(None, c, 3.0, 0)          # scripted weave (no policy needed)
    res = run(tr, c, CameraModel(), DetectorNoise(), EstimatorConfig(), 0)
    assert res["fix_rate"] > 0.6
    assert res["att_err_deg"]["rms"] < 6
