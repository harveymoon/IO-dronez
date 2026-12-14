import numpy as np
import pytest

from air65.vision.corners import corner_types

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SQ = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
GATE = np.vstack([SQ, SQ * 1.5]) * 50 + 300


def rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def test_corner_types_front_back_roll():
    assert corner_types(GATE)[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    mirrored = GATE * [-1, 1] + [900, 0]                       # seen from behind
    assert corner_types(mirrored)[0].tolist() == [1, 0, 3, 2, 5, 4, 7, 6]
    t, alt = corner_types((GATE - 300) @ rot(30).T + 300)
    assert t.tolist() == [0, 1, 2, 3, 4, 5, 6, 7] and (alt == -1).all()
    t, alt = corner_types((GATE - 300) @ rot(44).T + 300)       # near 45 deg: the other reading offered
    assert (alt >= 0).all()
    t, _ = corner_types((GATE - 300) @ rot(90).T + 300)         # rolled 90: labels follow the image
    assert t.tolist() == [1, 2, 3, 0, 5, 6, 7, 4]


@cuda
def test_renderer_matches_camera_model():
    from air65.course import oval_course
    from air65.estimator.camera import CameraModel
    from air65.estimator.eskf import so3_exp
    from air65.vision.render import Renderer, course_scene
    c, cam = oval_course(), CameraModel()
    p = np.array([-1.0, -1.0, -0.9])
    R = so3_exp(np.array([0.2, -0.5, 0.1]))
    ren = Renderer()
    sc = course_scene(c, (p + R @ cam.t_body_cam)[None], (R @ cam.R_body_cam)[None])
    r = ren.render(sc, K=ren.sample_intrinsics(1, fixed={"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "k1": 0, "k2": 0}))
    uv, vis = cam.project(np.array([c.corners_world(g) for g in c.gates]).reshape(-1, 3), p, R)
    rv = r["visible"][0].cpu().numpy()
    assert rv.sum() >= 8 and (vis | ~rv).all()                 # renderer-visible implies in view
    assert np.abs(r["corners"][0].cpu().numpy()[rv] - uv[rv]).max() < 1e-3


@cuda
def test_targets_decode_roundtrip():
    from air65.vision.detector import IN_H, IN_W, decode, make_targets
    corners = torch.tensor([[[100.3, 200.7], [500.0, 50.2], [719.0, 479.0]]], device="cuda")
    types = torch.tensor([[0, 5, 3]], device="cuda")
    vis = torch.tensor([[True, True, True]], device="cuda")
    t = make_targets(corners, types, vis, (720, 480))
    logit = torch.where(t["hm"] > 0.999, 10.0, -10.0)
    det = decode(logit, t["off"], (720, 480))[0]
    det = det[np.argsort(det[:, 2])]
    assert det[:, 2].tolist() == [0, 3, 5]
    want = corners[0].cpu().numpy()[[0, 2, 1]]
    assert np.abs(det[:, :2] - want).max() < 1e-3
