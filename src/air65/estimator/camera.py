"""Camera model: the Air65's FPV camera, tilted up on the body, with a fisheye lens.

Frames: body FRD (x forward, y right, z down). Camera frame is OpenCV's: z out of the lens,
x right in the image, y down in the image. With tilt 0 the camera looks along body x.
Tilt is up (nose-up direction), as on a whoop canopy.

Lens: OpenCV's fisheye (equidistant, Kannala-Brandt) model, r = f * theta(1 + k1 t^2 + ...).
The numbers here are a stand-in for the C03 camera through the analog link (720 x 480,
roughly 150 deg across) until the checkerboard calibration of stage 4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CameraModel:
    width: int = 720
    height: int = 480
    fx: float = 275.0
    fy: float = 275.0
    cx: float = 360.0
    cy: float = 240.0
    k: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    tilt_deg: float = 30.0
    offset_body: tuple[float, float, float] = (0.015, 0.0, -0.005)   # lens position in the body frame, m
    max_angle_deg: float = 80.0   # beyond this from the axis nothing is seen

    def __post_init__(self) -> None:
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)
        self.D = np.array(self.k, dtype=np.float64).reshape(4, 1)
        t = math.radians(self.tilt_deg)
        # camera axes expressed in the body frame (columns): x_cam = body y; z_cam = body x tilted up
        z_c = np.array([math.cos(t), 0.0, -math.sin(t)])
        x_c = np.array([0.0, 1.0, 0.0])
        y_c = np.cross(z_c, x_c)
        self.R_body_cam = np.stack([x_c, y_c, z_c], axis=1)     # cam -> body
        self.t_body_cam = np.array(self.offset_body, dtype=np.float64)

    # ---- projection ----------------------------------------------------------------------------

    def world_to_cam(self, pts_w: np.ndarray, pos_w: np.ndarray, R_wb: np.ndarray) -> np.ndarray:
        """pts_w (..., 3) -> camera-frame points (..., 3). R_wb: body -> world rotation."""
        p_b = (pts_w - pos_w) @ R_wb                 # world -> body: R_wb^T (p - pos)
        return (p_b - self.t_body_cam) @ self.R_body_cam

    def project_cam(self, p_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera-frame points (n, 3) -> pixels (n, 2) and a visibility mask (n,)."""
        p_c = np.asarray(p_c, dtype=np.float64).reshape(-1, 3)
        r = np.linalg.norm(p_c[:, :2], axis=1)
        theta = np.arctan2(r, p_c[:, 2])
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        td = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
        scale = np.where(r > 1e-9, td / np.maximum(r, 1e-9), 0.0)
        u = self.fx * p_c[:, 0] * scale + self.cx
        v = self.fy * p_c[:, 1] * scale + self.cy
        uv = np.stack([u, v], axis=1)
        vis = (theta < math.radians(self.max_angle_deg)) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return uv, vis

    def project(self, pts_w: np.ndarray, pos_w: np.ndarray, R_wb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.project_cam(self.world_to_cam(np.asarray(pts_w, dtype=np.float64).reshape(-1, 3), pos_w, R_wb))

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) -> normalised pinhole coordinates (n, 2), for PnP."""
        return cv2.fisheye.undistortPoints(np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)

    # ---- file ----------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("width", "height", "fx", "fy", "cx", "cy", "k", "tilt_deg",
                                              "offset_body", "max_angle_deg")}

    def save(self, path, **extra) -> None:
        """JSON: the model plus anything about how it was measured (rms, frames, date)."""
        import json
        from pathlib import Path
        d = self.to_dict()
        d["k"], d["offset_body"] = list(d["k"]), list(d["offset_body"])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({**d, "measured": extra}, indent=2))

    @classmethod
    def load(cls, path) -> "CameraModel":
        import json
        from pathlib import Path
        d = json.loads(Path(path).read_text())
        d.pop("measured", None)
        d["k"], d["offset_body"] = tuple(d["k"]), tuple(d["offset_body"])
        return cls(**d)
