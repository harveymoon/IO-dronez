import math

import cv2
import numpy as np

from air65.calib import ViewPicker, board_points, calibrate_lens, solve_mount
from air65.course import oval_course
from air65.estimator.camera import CameraModel


def _rot(rx, ry, rz):
    return cv2.Rodrigues(np.array([rx, ry, rz], float))[0]


def test_lens_calibration_recovers_a_fisheye():
    true = CameraModel(fx=262.0, fy=264.0, cx=355.0, cy=246.0, k=(0.03, -0.01, 0.0, 0.0))
    obj = board_points(9, 6, 0.025)
    rng = np.random.default_rng(0)
    picker = ViewPicker((720, 480), want=30)
    for _ in range(400):
        R = _rot(*rng.normal(0, 0.45, 3))
        t = np.array([rng.uniform(-0.25, 0.15), rng.uniform(-0.15, 0.1), rng.uniform(0.15, 0.45)])
        pc = obj @ R.T + t
        uv, vis = true.project_cam(pc)
        if vis.all():
            picker.offer(uv + rng.normal(0, 0.15, uv.shape))
    cam, rms, used = calibrate_lens(picker.views, obj, (720, 480))
    assert rms < 0.5 and used >= 10
    assert abs(cam.fx - 262) < 3 and abs(cam.cx - 355) < 3 and abs(cam.cy - 246) < 3
    th = np.radians(np.linspace(5, 75, 8))
    r = lambda c: c.fx * th * (1 + c.k[0] * th ** 2 + c.k[1] * th ** 4 + c.k[2] * th ** 6 + c.k[3] * th ** 8)
    assert np.abs(r(cam) - r(true)).max() < 2.0          # same lens mapping out to 75 deg


def test_mount_tilt_from_gates_on_the_pad(tmp_path):
    c = oval_course()
    true = CameraModel(tilt_deg=24.0)
    assumed = CameraModel(tilt_deg=30.0)
    st = c.start
    corners = np.array([c.corners_world(g) for g in c.gates]).reshape(-1, 3)
    from air65.vision.corners import corner_types
    uv, vis = true.project(corners, np.array(st["position"], float), np.eye(3))
    types = corner_types(uv.reshape(-1, 8, 2))[0].reshape(-1)
    rng = np.random.default_rng(1)
    frames = [np.column_stack([uv[vis] + rng.normal(0, 1.0, (vis.sum(), 2)), types[vis]]) for _ in range(20)]
    r = solve_mount(assumed, c, frames, st["position"], st["yaw_deg"])
    assert abs(r["tilt_deg"] - 24.0) < 0.7
    assert r["camera_pos_error_m"] < 0.05
    p = tmp_path / "cam.json"
    true.save(p, note="x")
    assert CameraModel.load(p).tilt_deg == 24.0
