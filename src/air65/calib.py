"""Camera calibration for the real Air65 video: the lens, then the mount.

Lens (`air65 calib-lens`): hold a printed checkerboard in front of the drone and move it around
the whole picture, near and far, tilted. Views where the board is found and that add coverage are
kept; then OpenCV's fisheye model (the one the estimator uses) is fitted. Writes the camera file.

Mount (`air65 calib-mount`): with the drone level on the start pad (the course file's start
pose), the gate corners the detector sees are matched to the course and the camera's pose is
solved (PnP). That gives the real camera tilt (and how far the pad pose is off). Updates the
camera file's tilt_deg.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .estimator.camera import CameraModel


# ---- lens -----------------------------------------------------------------------------------------

def board_points(cols: int, rows: int, square_m: float) -> np.ndarray:
    """Inner-corner grid (cols x rows) in the board's plane, metres, (n, 3)."""
    g = np.zeros((rows * cols, 3), np.float64)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return g


def find_board(img_bgr: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(grey, (cols, rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return c.reshape(-1, 2).astype(np.float64) if ok else None


class ViewPicker:
    """Keeps views that add something: new image regions or a different board size/tilt."""

    def __init__(self, size: tuple[int, int], grid=(6, 4), want: int = 40) -> None:
        self.size, self.grid, self.want = size, grid, want
        self.cover = np.zeros(grid[::-1], int)
        self.views: list[np.ndarray] = []
        self.sigs: list[np.ndarray] = []

    def offer(self, corners: np.ndarray) -> bool:
        w, h = self.size
        cx, cy = corners.mean(0)
        span = np.ptp(corners, 0)
        sig = np.array([cx / w, cy / h, span[0] / w, span[1] / h])
        gx = np.clip((corners[:, 0] / w * self.grid[0]).astype(int), 0, self.grid[0] - 1)
        gy = np.clip((corners[:, 1] / h * self.grid[1]).astype(int), 0, self.grid[1] - 1)
        new_cells = int((self.cover[gy, gx] == 0).sum())
        novel = not self.sigs or np.min(np.linalg.norm(np.array(self.sigs) - sig, axis=1)) > 0.08
        if len(self.views) < self.want and (new_cells > 0 or novel):
            self.views.append(corners)
            self.sigs.append(sig)
            np.add.at(self.cover, (gy, gx), 1)
            return True
        return False

    @property
    def coverage(self) -> float:
        return float((self.cover > 0).mean())


def calibrate_lens(views: list[np.ndarray], obj: np.ndarray, size: tuple[int, int]) -> tuple[CameraModel, float, int]:
    """Fisheye fit; drops views that make it ill-conditioned. Returns (model, rms px, views used)."""
    views = list(views)
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_CHECK_COND
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-7)
    while len(views) >= 6:
        op = [obj.reshape(1, -1, 3) for _ in views]
        ip = [v.reshape(1, -1, 2) for v in views]
        K, D = np.eye(3), np.zeros((4, 1))
        try:
            rms, K, D, _, _ = cv2.fisheye.calibrate(op, ip, size, K, D, flags=flags, criteria=crit)
        except cv2.error as e:
            # "CALIB_CHECK_COND - Ill-conditioned matrix for input array N": drop that view
            msg = str(e)
            idx = [int(t) for t in msg.replace(".", " ").split() if t.isdigit()]
            bad = idx[-1] if idx and idx[-1] < len(views) else len(views) - 1
            views.pop(bad)
            continue
        cam = CameraModel(width=size[0], height=size[1], fx=float(K[0, 0]), fy=float(K[1, 1]),
                          cx=float(K[0, 2]), cy=float(K[1, 2]), k=tuple(float(x) for x in D.ravel()))
        return cam, float(rms), len(views)
    raise RuntimeError("not enough usable checkerboard views")


# ---- mount ----------------------------------------------------------------------------------------

def solve_mount(cam: CameraModel, course, frames_dets: list[np.ndarray], pad_pos, pad_yaw_deg: float,
                match_px: float = 40.0) -> dict:
    """Detections (each (n, 3): u, v, type) from frames of the drone sitting still on the pad ->
    the camera's pose. Matching uses the typed corners predicted with the current tilt."""
    from .vision.corners import corner_types
    corners = np.array([course.corners_world(g) for g in course.gates])          # (G, 8, 3)
    yaw = math.radians(pad_yaw_deg)
    R_wb = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    pad = np.asarray(pad_pos, float)
    uv, vis = cam.project(corners.reshape(-1, 3), pad, R_wb)
    types = corner_types(uv.reshape(-1, 8, 2))[0].reshape(-1)
    obj, img = [], []
    for det in frames_dets:
        for u, v, t in det[:, :3]:
            cand = np.nonzero(vis & (types == int(t)))[0]
            if len(cand) == 0:
                continue
            d = np.linalg.norm(uv[cand] - [u, v], axis=1)
            j = int(np.argmin(d))
            if d[j] < match_px:
                obj.append(corners.reshape(-1, 3)[cand[j]])
                img.append([u, v])
    if len(obj) < 6:
        raise RuntimeError(f"only {len(obj)} corner matches; is the drone on the pad facing a gate?")
    obj, img = np.array(obj), np.array(img)
    norm = cam.undistort_points(img)                                              # pinhole, normalised
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, norm, np.eye(3), None, reprojectionError=0.01,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("PnP failed")
    R_cw, _ = cv2.Rodrigues(rvec)                     # world -> cam
    R_wc = R_cw.T
    cam_pos = -R_wc @ tvec.ravel()
    R_bc = R_wb.T @ R_wc                              # cam -> body, assuming the pad pose
    z = R_bc[:, 2]                                    # lens axis in the body frame
    tilt = math.degrees(math.atan2(-z[2], z[0]))
    yaw_off = math.degrees(math.atan2(z[1], z[0]))
    expected = pad + R_wb @ cam.t_body_cam
    return {"tilt_deg": tilt, "lens_yaw_offset_deg": yaw_off, "matches": len(obj),
            "inliers": int(len(inl)) if inl is not None else 0,
            "camera_pos": cam_pos.tolist(), "camera_pos_error_m": float(np.linalg.norm(cam_pos - expected))}


# ---- commands -------------------------------------------------------------------------------------

def cmd_calib_lens(a, make_video, first_frame) -> None:
    src = make_video(a)
    obj = board_points(a.cols, a.rows, a.square)
    picker = None
    tried = 0
    print(f"show the {a.cols}x{a.rows} (inner corners) board all over the picture; q to finish early")
    with src:
        f = first_frame(src)
        size = (f.image.shape[1], f.image.shape[0])
        picker = ViewPicker(size, want=a.views)
        seq = -1
        while len(picker.views) < a.views:
            f = src.wait_next(seq, timeout=2.0)
            if f is None:
                raise SystemExit(f"video stopped: {src.error}")
            seq = f.seq
            tried += 1
            if tried % 2:
                continue
            c = find_board(f.image, a.cols, a.rows)
            took = c is not None and picker.offer(c)
            if a.preview:
                im = f.image.copy()
                if c is not None:
                    cv2.drawChessboardCorners(im, (a.cols, a.rows), c.reshape(-1, 1, 2).astype(np.float32), True)
                cv2.putText(im, f"views {len(picker.views)}/{a.views}  coverage {picker.coverage:.0%}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if took else (255, 255, 255), 2)
                cv2.imshow("calib-lens", im)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    cam, rms, used = calibrate_lens(picker.views, obj, size)
    if a.out_exists:
        old = CameraModel.load(a.out)
        cam = CameraModel(**{**old.to_dict(), **{k: getattr(cam, k) for k in ("width", "height", "fx", "fy", "cx", "cy", "k")}})
    cam.save(a.out, lens_rms_px=round(rms, 3), lens_views=used, lens_coverage=round(picker.coverage, 2),
             lens_date=time.strftime("%Y-%m-%d %H:%M"))
    print(f"rms {rms:.3f} px from {used} views, coverage {picker.coverage:.0%}: fx {cam.fx:.1f} fy {cam.fy:.1f} "
          f"cx {cam.cx:.1f} cy {cam.cy:.1f} k {np.round(cam.k, 4).tolist()} -> {a.out}")
    if rms > 1.0:
        print("rms above 1 px: try again with steadier, sharper views")


def cmd_calib_mount(a, make_video, first_frame) -> None:
    from .course import Course
    from .vision.detector import Detector
    course = Course.load(a.course)
    cam = CameraModel.load(a.camera)
    det = Detector(a.detector)
    dets = []
    with make_video(a) as src:
        first_frame(src)
        seq = -1
        while len(dets) < a.frames:
            f = src.wait_next(seq, timeout=2.0)
            if f is None:
                raise SystemExit(f"video stopped: {src.error}")
            seq = f.seq
            dets.append(det(f.image))
    st = course.start
    r = solve_mount(cam, course, dets, st["position"], st.get("yaw_deg", 0.0))
    print(json_dump(r))
    if r["camera_pos_error_m"] > 0.15:
        print("the camera is far from where the pad pose puts it: check the pad position in the course file")
    if not a.dry_run:
        cam2 = CameraModel(**{**cam.to_dict(), "tilt_deg": round(r["tilt_deg"], 2)})
        meas = __import__("json").loads(open(a.camera).read()).get("measured", {})
        cam2.save(a.camera, **meas, mount=r, mount_date=time.strftime("%Y-%m-%d %H:%M"))
        print(f"tilt {r['tilt_deg']:.1f} deg written to {a.camera}")


def json_dump(d) -> str:
    import json
    return json.dumps(d, indent=2, default=float)
