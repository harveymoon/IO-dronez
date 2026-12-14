"""The real-time simulator rig, in its own processes so it runs beside the pilot as the real drone
and camera do (one Python process can't step the simulator, render and fly in 10 ms).

  drone process   QuadSim on the CPU at 100 Hz wall-clock (flight controller at 1 kHz to fit),
                  reading the sticks and arm flag the pilot sets, publishing its pose history
  camera process  renders the course from the published pose at 59.94 Hz (at the detector's
                  resolution, then scaled to 720 x 480), adds analog artefacts, and hands each
                  frame over in shared memory `video_delay` after its capture time

The parent side gives the pilot the same interfaces as the hardware: `RigLink` (set_sticks / arm
/ disarm / armed / start / close) and `RigCamera` (a VideoSource). Clocks: perf_counter_ns is the
system-wide QPC on Windows, so every process stamps on the same clock.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import queue
import time
from multiprocessing import shared_memory

import numpy as np

from ..timing import now_ns
from ..video import VideoSource

POSE_N = 256             # pose ring entries (2.5 s at 100 Hz)
POSE_W = 8               # t_ns, x, y, z, qw, qx, qy, qz
FRAME_SLOTS = 8
W, H = 720, 480


class _Shared:
    def __init__(self) -> None:
        self.ctrl = mp.Array("d", 5)              # roll, pitch, yaw, throttle, armed
        self.pose = mp.Array("d", POSE_N * POSE_W)
        self.pose_i = mp.Value("l", -1)           # newest pose index
        self.state = mp.Array("d", 4)             # v_bat, crashed, gates passed (truth), running
        self.stop = mp.Event()
        self.ready = mp.Event()
        self.frames = mp.Queue(maxsize=FRAME_SLOTS - 2)
        self.shm = shared_memory.SharedMemory(create=True, size=FRAME_SLOTS * W * H * 3)


def _drone_main(sh: _Shared, course_path: str, seed: int, link_delay_ms: float, scale: float) -> None:
    import torch
    from ..course import Course
    from ..sim.gates import GateTracker
    from ..sim.params import DroneParams
    from ..sim.quad import QuadSim, euler_to_quat
    from ..timing import Ticker, set_timer_resolution_1ms
    set_timer_resolution_1ms()
    torch.set_num_threads(1)
    course = Course.load(course_path)
    p = DroneParams().with_(pid_hz=1000.0)
    sim = QuadSim(1, p, device="cpu", control_hz=100, seed=seed)
    st = course.start
    q0 = euler_to_quat(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(math.radians(st.get("yaw_deg", 0.0))))
    sim.reset(pos=torch.tensor(st["position"], dtype=torch.float32), quat=q0, armed=False, spinning=False,
              delay_ms=link_delay_ms)
    gates = GateTracker(course, 1, "cpu")
    gates.reset()
    sim.step(torch.zeros(1, 4))                   # warm up
    tick = Ticker(100.0 * scale)        # scale < 1: slow motion (sim time = wall time x scale)
    k = 0
    sh.ready.set()
    while not sh.stop.is_set():
        tick.wait()
        c = np.frombuffer(sh.ctrl.get_obj())
        s = sim.s
        s["armed"][0] = bool(c[4] > 0.5) and not bool(s["crashed"][0])
        prev = s["pos"].clone()
        sim.step(torch.as_tensor(c[None, :4].copy(), dtype=torch.float32))
        s = sim.s
        gates.update(prev, s["pos"])
        i = k % POSE_N
        row = np.concatenate([[float(now_ns())], s["pos"][0].numpy(), s["quat"][0].numpy()])
        sh.pose[i * POSE_W:(i + 1) * POSE_W] = row.tolist()
        sh.pose_i.value = i
        sh.state[0] = float(s["v_bat"][0])
        sh.state[1] = float(bool(s["crashed"][0]))
        sh.state[2] = float(gates.passed[0])
        sh.state[3] = float(tick.overruns)
        k += 1


def _camera_main(sh: _Shared, course_path: str, seed: int, video_delay_s: float, cam_dict: dict, scale: float) -> None:
    import cv2
    import torch
    from ..course import Course
    from ..estimator.camera import CameraModel
    from ..sim.quad import quat_to_mat
    from ..timing import set_timer_resolution_1ms
    from ..vision.artefacts import AnalogArtefacts
    from ..vision.detector import IN_H, IN_W
    from ..vision.render import RenderConfig, Renderer, course_scene
    set_timer_resolution_1ms()
    torch.set_num_threads(1)
    course = Course.load(course_path)
    cam = CameraModel(**cam_dict)
    sc_ = IN_W / W
    ren = Renderer(RenderConfig(width=IN_W, height=IN_H), seed=seed)
    art = AnalogArtefacts(seed=seed, width=IN_W, height=IN_H)
    tex = ren._textures(1)
    K = {"fx": cam.fx * sc_, "fy": cam.fy * sc_, "cx": (cam.cx + 0.5) * sc_ - 0.5, "cy": (cam.cy + 0.5) * sc_ - 0.5,
         "k1": cam.k[0], "k2": cam.k[1]}
    buf = np.ndarray((FRAME_SLOTS, H, W, 3), np.uint8, buffer=sh.shm.buf)
    period = int(1e9 / (59.94 * scale))
    delay = int(video_delay_s * 1e9 / scale)
    sh.ready.wait()
    t_cap = now_ns() + period
    slot = 0
    in_flight: list[tuple[int, int]] = []          # (arrival ns, slot): frames on their way, like a real link
    while not sh.stop.is_set():
        nxt = min([t_cap] + [t for t, _ in in_flight])
        while now_ns() < nxt and not sh.stop.is_set():
            time.sleep(0.0005)
        now = now_ns()
        # deliver what has arrived
        for item in [x for x in in_flight if x[0] <= now]:
            in_flight.remove(item)
            try:
                sh.frames.put_nowait((item[1], now, item[0] - delay))
            except queue.Full:
                pass                                # the pilot fell behind: frame dropped
        if now < t_cap:
            continue
        # capture: render from the pose at the capture moment
        pose = _pose_at(sh, t_cap)
        if pose is not None:
            p, q = pose
            R = quat_to_mat(torch.tensor(q)).numpy()
            sc = course_scene(course, (p + R @ cam.t_body_cam)[None], (R @ cam.R_body_cam)[None])
            r = ren.render(sc, K=ren.sample_intrinsics(1, fixed=K), textures=tex)
            img = (art(r["image"])[0].flip(0).permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
            buf[slot] = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
            in_flight.append((t_cap + delay, slot))
            slot = (slot + 1) % FRAME_SLOTS
        t_cap += period
        if now_ns() > t_cap + period:               # rendering fell behind: skip to now
            t_cap = now_ns() + period // 4


def _pose_at(sh: _Shared, t_ns: int):
    i = sh.pose_i.value
    if i < 1:
        return None
    a = np.frombuffer(sh.pose.get_obj()).reshape(POSE_N, POSE_W).copy()
    ts = a[:, 0]
    valid = ts > 0
    order = np.argsort(np.where(valid, ts, np.inf))
    a, ts = a[order], ts[order]
    n = int(valid.sum())
    a, ts = a[:n], ts[:n]
    j = int(np.clip(np.searchsorted(ts, t_ns) - 1, 0, n - 2))
    f = float(np.clip((t_ns - ts[j]) / max(ts[j + 1] - ts[j], 1), 0, 1))
    pos = a[j, 1:4] + (a[j + 1, 1:4] - a[j, 1:4]) * f
    q = a[j if f < 0.5 else j + 1, 4:8]
    return pos, q


class RigLink:
    """The pilot's link to the simulated drone (same methods the ElrsLink has)."""

    def __init__(self, course_path: str, seed: int = 0, link_delay_ms: float = 25.0, video_delay_s: float = 0.035,
                 cam_dict: dict | None = None, scale: float = 1.0) -> None:
        """scale < 1 runs the rig in slow motion (the pilot must use the same time scale)."""
        from ..estimator.camera import CameraModel
        self.sh = _Shared()
        cam_dict = cam_dict or CameraModel().to_dict()
        self.procs = [mp.Process(target=_drone_main, args=(self.sh, course_path, seed, link_delay_ms, scale), daemon=True,
                                 name="rig-drone"),
                      mp.Process(target=_camera_main, args=(self.sh, course_path, seed, video_delay_s, cam_dict, scale),
                                 daemon=True, name="rig-camera")]
        self.status = {}

    def start(self) -> "RigLink":
        for p in self.procs:
            p.start()
        if not self.sh.ready.wait(60):
            raise RuntimeError("simulator process did not start")
        return self

    def set_sticks(self, roll, pitch, yaw, throttle) -> None:
        with self.sh.ctrl.get_lock():
            self.sh.ctrl[0:4] = [float(roll), float(pitch), float(yaw), float(throttle)]

    def arm(self) -> bool:
        if self.sh.ctrl[3] > 0.02:
            return False
        self.sh.ctrl[4] = 1.0
        return True

    def disarm(self, why: str = "disarm") -> None:
        self.sh.ctrl[4] = 0.0

    @property
    def armed(self) -> bool:
        return self.sh.ctrl[4] > 0.5

    @property
    def v_bat(self) -> float:
        return self.sh.state[0] or 4.2

    @property
    def truth(self) -> dict:
        return {"crashed": bool(self.sh.state[1]), "gates_true": int(self.sh.state[2]),
                "sim_overruns": int(self.sh.state[3])}

    def close(self, disarm_s: float = 0.3) -> None:
        self.disarm()
        time.sleep(0.05)
        self.sh.stop.set()
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        self.sh.shm.close()
        self.sh.shm.unlink()


class RigCamera(VideoSource):
    """Frames from the camera process, as a VideoSource."""
    name = "sim-rig"

    def __init__(self, link: RigLink) -> None:
        super().__init__()
        self.link = link
        self.buf = np.ndarray((FRAME_SLOTS, H, W, 3), np.uint8, buffer=link.sh.shm.buf)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                slot, t_ns, _ = self.link.sh.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            self._emit(self.buf[slot].copy(), t_ns)
