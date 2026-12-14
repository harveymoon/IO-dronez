"""Synthetic FPV frames for training the gate-corner detector, made on the GPU.

Each batch element is its own scene: a box room with procedural textures (noise, tiles, posters,
lights), one to four gate boards (the course's 600 mm board with a 400 mm opening, on a stand),
and a camera somewhere near a gate, mostly looking at it, at racing roll angles, sometimes from
behind. Every pixel's ray is cast through the fisheye model (OpenCV Kannala-Brandt, randomised
around the Air65 placeholder camera) and shaded by what it hits first.

Returns the clean image plus labels: each corner's pixel position, its image type
(vision.corners) and whether it is visible (in the image, in front, not hidden behind another
gate, board not edge-on). `artefacts.py` turns the clean image into analog video.

World frame as everywhere else: z down, floor at z = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .corners import corner_types

# surfaces
VOID, FLOOR, WALL, CEIL, GATE_FRONT, GATE_BACK, STAND = range(7)
N_SURF = 7


@dataclass
class RenderConfig:
    width: int = 720
    height: int = 480
    f: tuple[float, float] = (240.0, 310.0)          # fisheye focal length, px
    c_jitter: float = 14.0                           # principal point jitter, px
    k1: tuple[float, float] = (-0.03, 0.05)
    k2: tuple[float, float] = (-0.01, 0.01)
    max_theta_deg: float = 98.0                      # the lens circle
    max_gates: int = 4
    inner_half: float = 0.20                         # board-600: 400 mm opening
    outer_half: float = 0.30
    size_jitter: float = 0.03                        # relative
    stand_half_w: tuple[float, float] = (0.008, 0.04)
    gate_height: tuple[float, float] = (0.5, 1.6)    # opening centre above the floor
    room_half_x: tuple[float, float] = (2.5, 7.0)
    room_half_y: tuple[float, float] = (2.0, 6.0)
    room_h: tuple[float, float] = (2.4, 4.5)
    cam_dist: tuple[float, float] = (0.2, 6.0)       # to the target gate (log-uniform)
    behind_prob: float = 0.25                        # camera on the far side of the target gate
    wander_prob: float = 0.12                        # look anywhere
    look_jitter_deg: float = 35.0
    roll_sigma_deg: float = 35.0
    wild_roll_prob: float = 0.15
    edge_on_cos: float = 0.17                        # corners not labelled if the board is nearer edge-on


def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def look_rotation(fwd: np.ndarray, roll: float) -> np.ndarray:
    """Camera -> world rotation (columns x right, y down, z forward) for a forward direction."""
    z = fwd / np.linalg.norm(fwd)
    down = np.array([0.0, 0.0, 1.0])
    x = np.cross(down, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return _rot(z, roll) @ R


class SceneSampler:
    def __init__(self, cfg: RenderConfig, seed: int = 0) -> None:
        self.cfg, self.rng = cfg, np.random.default_rng(seed)

    def sample(self, B: int) -> dict[str, np.ndarray]:
        c, r = self.cfg, self.rng
        G = c.max_gates
        out = {k: [] for k in ("room", "gate_pos", "gate_yaw", "gate_size", "gate_on", "stand_w", "cam_pos", "R_wc")}
        for _ in range(B):
            X, Y, H = r.uniform(*c.room_half_x), r.uniform(*c.room_half_y), r.uniform(*c.room_h)
            n = int(r.integers(1, G + 1))
            pos, yaw = np.zeros((G, 3)), np.zeros(G)
            k = 0
            for _try in range(60):
                if k == n:
                    break
                p = np.array([r.uniform(-X + 0.6, X - 0.6), r.uniform(-Y + 0.6, Y - 0.6), -r.uniform(*c.gate_height)])
                p[2] = max(p[2], -(H - 0.4))
                if k and np.min(np.linalg.norm(pos[:k, :2] - p[:2], axis=1)) < 0.9:
                    continue
                pos[k], yaw[k] = p, r.uniform(-math.pi, math.pi)
                k += 1
            on = np.arange(G) < k
            size = 1 + r.uniform(-c.size_jitter, c.size_jitter)
            # camera around gate 0
            nrm = np.array([math.cos(yaw[0]), math.sin(yaw[0]), 0.0])
            side = -1.0 if r.random() > c.behind_prob else 1.0          # -1: approach side (sees the front)
            d = math.exp(r.uniform(math.log(c.cam_dist[0]), math.log(c.cam_dist[1])))
            az, el = r.uniform(-1.3, 1.3), r.uniform(-0.6, 0.6)
            dirn = _rot(np.array([0, 0, 1.0]), az) @ (side * nrm)
            dirn = _rot(np.cross(dirn, [0, 0, 1.0]) + 1e-9, el) @ dirn
            cam = pos[0] + dirn * d
            cam = np.array([np.clip(cam[0], -X + 0.1, X - 0.1), np.clip(cam[1], -Y + 0.1, Y - 0.1),
                            np.clip(cam[2], -H + 0.1, -0.04)])
            if r.random() < c.wander_prob:
                fwd = r.normal(size=3)
                fwd[2] *= 0.4
            else:
                tgt = pos[0] + r.normal(0, 0.25, 3)
                fwd = tgt - cam
                if np.linalg.norm(fwd) < 1e-3:
                    fwd = -dirn
                j = r.normal(0, math.radians(c.look_jitter_deg) / 2, 2)
                fwd = _rot(np.array([0, 0, 1.0]), j[0]) @ fwd
                fwd = _rot(np.cross(fwd, [0, 0, 1.0]) + 1e-9, j[1]) @ fwd
            roll = r.uniform(-2.6, 2.6) if r.random() < c.wild_roll_prob else r.normal(0, math.radians(c.roll_sigma_deg))
            out["room"].append([X, Y, H])
            out["gate_pos"].append(pos)
            out["gate_yaw"].append(yaw)
            out["gate_size"].append(np.full(G, size))
            out["gate_on"].append(on)
            out["stand_w"].append(np.full(G, r.uniform(*c.stand_half_w)))
            out["cam_pos"].append(cam)
            out["R_wc"].append(look_rotation(fwd, roll))
        return {k: np.array(v) for k, v in out.items()}


def course_scene(course, cam_pos: np.ndarray, R_wc: np.ndarray, room=(4.0, 3.0, 3.0), max_gates: int | None = None,
                 stand_half_w: float = 0.02) -> dict[str, np.ndarray]:
    """A scene with a course's gates, for rendering frames along a simulated flight.
    cam_pos (B, 3), R_wc (B, 3, 3)."""
    B = len(cam_pos)
    G = max_gates or len(course.gates)
    pos, yaw, on = np.zeros((G, 3)), np.zeros(G), np.zeros(G, bool)
    for i, g in enumerate(course.gates[:G]):
        pos[i], yaw[i], on[i] = g.position, math.radians(g.yaw_deg), True
    rep = lambda a: np.repeat(a[None], B, 0)
    return {"room": rep(np.array(room, float)), "gate_pos": rep(pos), "gate_yaw": rep(yaw),
            "gate_size": np.ones((B, G)), "gate_on": rep(on), "stand_w": np.full((B, G), stand_half_w),
            "cam_pos": np.asarray(cam_pos, float), "R_wc": np.asarray(R_wc, float)}


def _tri(x: torch.Tensor) -> torch.Tensor:
    """Mirror-repeat coordinate into [-1, 1] (seamless tiling with grid_sample)."""
    return 2 * torch.abs(torch.remainder(x, 2.0) - 1.0) - 1.0


class Renderer:
    def __init__(self, cfg: RenderConfig | None = None, device: str = "cuda", seed: int = 0) -> None:
        self.cfg = cfg or RenderConfig()
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.rng = np.random.default_rng(seed + 1)
        H, W = self.cfg.height, self.cfg.width
        v, u = torch.meshgrid(torch.arange(H, device=self.dev, dtype=torch.float32),
                              torch.arange(W, device=self.dev, dtype=torch.float32), indexing="ij")
        self.uv = torch.stack([u, v], -1)                                     # (H, W, 2)

    # ---- camera --------------------------------------------------------------------------------

    def sample_intrinsics(self, B: int, fixed: dict | None = None) -> dict[str, torch.Tensor]:
        c, r = self.cfg, self.rng
        if fixed is not None:
            t = lambda k: torch.full((B,), float(fixed[k]), device=self.dev)
            return {"fx": t("fx"), "fy": t("fy"), "cx": t("cx"), "cy": t("cy"),
                    "k1": t("k1"), "k2": t("k2")}
        f = r.uniform(*c.f, B)
        tt = lambda a: torch.tensor(a, device=self.dev, dtype=torch.float32)
        return {"fx": tt(f), "fy": tt(f * r.uniform(0.97, 1.03, B)),
                "cx": tt(c.width / 2 + r.uniform(-c.c_jitter, c.c_jitter, B)),
                "cy": tt(c.height / 2 + r.uniform(-c.c_jitter, c.c_jitter, B)),
                "k1": tt(r.uniform(*c.k1, B)), "k2": tt(r.uniform(*c.k2, B))}

    def rays(self, K: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Camera-frame unit rays (B, H, W, 3) and the lens-circle mask (B, H, W)."""
        ex = lambda k: K[k][:, None, None]
        mx = (self.uv[..., 0] - ex("cx")) / ex("fx")
        my = (self.uv[..., 1] - ex("cy")) / ex("fy")
        rd = torch.sqrt(mx * mx + my * my).clamp_min(1e-9)
        th = rd.clone()
        k1, k2 = ex("k1"), ex("k2")
        for _ in range(8):                                   # Newton: th(1 + k1 th^2 + k2 th^4) = rd
            t2 = th * th
            fval = th * (1 + k1 * t2 + k2 * t2 * t2) - rd
            fd = 1 + 3 * k1 * t2 + 5 * k2 * t2 * t2
            th = (th - fval / fd.clamp_min(0.2)).clamp(0, 3.0)
        s = torch.sin(th) / rd
        d = torch.stack([mx * s, my * s, torch.cos(th)], -1)
        return d, th < math.radians(self.cfg.max_theta_deg)

    def project(self, pts_w: torch.Tensor, cam_pos: torch.Tensor, R_wc: torch.Tensor, K: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """World points (B, N, 3) -> pixels (B, N, 2) and camera-frame z (B, N)."""
        pc = torch.einsum("bnj,bji->bni", pts_w - cam_pos[:, None], R_wc)      # R_wc^T (p - c)
        r = torch.linalg.norm(pc[..., :2], dim=-1).clamp_min(1e-9)
        th = torch.atan2(r, pc[..., 2])
        t2 = th * th
        td = th * (1 + K["k1"][:, None] * t2 + K["k2"][:, None] * t2 * t2)
        u = K["fx"][:, None] * pc[..., 0] / r * td + K["cx"][:, None]
        v = K["fy"][:, None] * pc[..., 1] / r * td + K["cy"][:, None]
        return torch.stack([u, v], -1), th

    # ---- textures ------------------------------------------------------------------------------

    def _textures(self, B: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample texture for each surface (B, S, 3, T, T) and its tile size in metres (B, S)."""
        g, dev, T = self.gen, self.dev, 64
        rnd = lambda *s: torch.rand(*s, generator=g, device=dev)
        S = N_SURF
        base = rnd(B, S, 3, 1, 1)
        # gates: often saturated colours or white/black; rooms: muted
        sat = rnd(B, S, 1, 1, 1)
        grey = base.mean(2, keepdim=True)
        mute = torch.tensor([0, 0.75, 0.75, 0.85, 0.1, 0.4, 0.3], device=dev).view(1, S, 1, 1, 1)
        base = grey + (base - grey) * (1 - mute * sat)
        lo = F.interpolate(rnd(B * S, 3, 6, 6) - 0.5, size=(T, T), mode="bicubic", align_corners=False).view(B, S, 3, T, T)
        hi = rnd(B, S, 3, T, T) - 0.5
        amp_lo = rnd(B, S, 1, 1, 1) * torch.tensor([0, .5, .5, .3, .15, .3, .2], device=dev).view(1, S, 1, 1, 1)
        amp_hi = rnd(B, S, 1, 1, 1) * torch.tensor([0, .25, .2, .1, .06, .15, .1], device=dev).view(1, S, 1, 1, 1)
        tex = base + amp_lo * lo + amp_hi * hi
        # tiles / stripes on floor and walls
        yy, xx = torch.meshgrid(torch.arange(T, device=dev), torch.arange(T, device=dev), indexing="ij")
        for s in (FLOOR, WALL):
            n = (rnd(B) * 6).floor().long() + 1
            grid = ((xx[None] % (T // n.view(-1, 1, 1)).clamp_min(2)) == 0) | ((yy[None] % (T // n.view(-1, 1, 1)).clamp_min(2)) == 0)
            on = (rnd(B) < 0.5).view(-1, 1, 1)
            tex[:, s] = tex[:, s] * (1 - 0.35 * (grid & on).float()[:, None] * rnd(B, 1, 1, 1))
        # posters, mats, lights: rectangles with corners of their own (distractors)
        for s, n_rect, bright in ((WALL, 6, False), (FLOOR, 3, False), (CEIL, 4, True)):
            for _ in range(n_rect):
                x0, y0 = (rnd(B) * T).long(), (rnd(B) * T).long()
                w, h = (rnd(B) * T / 2).long() + 2, (rnd(B) * T / 2).long() + 2
                m = ((xx[None] >= x0.view(-1, 1, 1)) & (xx[None] < (x0 + w).view(-1, 1, 1)) &
                     (yy[None] >= y0.view(-1, 1, 1)) & (yy[None] < (y0 + h).view(-1, 1, 1)) &
                     (rnd(B) < 0.6).view(-1, 1, 1))
                col = torch.ones(B, 3, 1, 1, device=dev) * 1.6 if bright else rnd(B, 3, 1, 1)
                tex[:, s] = torch.where(m[:, None], col, tex[:, s])
        tile = torch.empty(B, S, device=dev)
        lo_m = torch.tensor([1, 0.8, 0.8, 1.0, 0.3, 0.3, 0.3], device=dev)
        hi_m = torch.tensor([1, 5.0, 6.0, 6.0, 1.2, 1.2, 1.0], device=dev)
        tile[:] = lo_m + (hi_m - lo_m) * rnd(B, S)
        return tex.clamp(0, 1.8), tile

    # ---- render --------------------------------------------------------------------------------

    @torch.no_grad()
    def render(self, scene: dict[str, np.ndarray], K: dict[str, torch.Tensor] | None = None,
               textures: tuple | None = None) -> dict[str, torch.Tensor]:
        c, dev = self.cfg, self.dev
        tt = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
        B = len(scene["cam_pos"])
        K = K or self.sample_intrinsics(B)
        d_c, lens = self.rays(K)
        R = tt(scene["R_wc"])
        o = tt(scene["cam_pos"])
        d = torch.einsum("bij,bhwj->bhwi", R, d_c)                         # world rays
        ox, oy, oz = (o[:, i].view(B, 1, 1) for i in range(3))
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        room = tt(scene["room"])
        X, Y, Hh = (room[:, i].view(B, 1, 1) for i in range(3))
        eps = 1e-6
        sx = torch.where(dx >= 0, X, -X)
        sy = torch.where(dy >= 0, Y, -Y)
        tx = (sx - ox) / torch.where(dx.abs() < eps, torch.full_like(dx, eps), dx)
        ty = (sy - oy) / torch.where(dy.abs() < eps, torch.full_like(dy, eps), dy)
        tz = (torch.where(dz >= 0, torch.zeros_like(dz), -Hh) - oz) / torch.where(dz.abs() < eps, torch.full_like(dz, eps), dz)
        tx, ty, tz = (t.where(t > 0, torch.full_like(t, 1e9)) for t in (tx, ty, tz))
        t_best = torch.minimum(torch.minimum(tx, ty), tz)
        surf = torch.where(t_best == tz, torch.where(dz >= 0, FLOOR, CEIL), WALL).long()
        px, py, pz = ox + dx * t_best, oy + dy * t_best, oz + dz * t_best
        wall_x = (t_best == tx)
        # texture coordinates (metres in the surface)
        tu = torch.where(surf == WALL, torch.where(wall_x, py + 31.7 * (sx > 0), px + 17.3 * (sy > 0)), px)
        tv = torch.where(surf == WALL, pz, py)
        shade = torch.ones_like(t_best)
        gid = torch.full_like(surf, -1)
        # gates
        gp, gy = tt(scene["gate_pos"]), tt(scene["gate_yaw"])
        gs, gon, sw = tt(scene["gate_size"]), torch.as_tensor(scene["gate_on"], device=dev), tt(scene["stand_w"])
        for g in range(gp.shape[1]):
            cy_, sy_ = torch.cos(gy[:, g]).view(B, 1, 1), torch.sin(gy[:, g]).view(B, 1, 1)
            cxg, cyg, czg = (gp[:, g, i].view(B, 1, 1) for i in range(3))
            dn = dx * cy_ + dy * sy_
            t = ((cxg - ox) * cy_ + (cyg - oy) * sy_) / torch.where(dn.abs() < eps, torch.full_like(dn, eps), dn)
            hx, hy, hz = ox + dx * t - cxg, oy + dy * t - cyg, oz + dz * t - czg
            ly = -hx * sy_ + hy * cy_                                       # along the board (right)
            lz = hz                                                        # down
            s_ = gs[:, g].view(B, 1, 1)
            io, ii = c.outer_half * s_, c.inner_half * s_
            board = (ly.abs() < io) & (lz.abs() < io) & ~((ly.abs() < ii) & (lz.abs() < ii))
            stand = (ly.abs() < sw[:, g].view(B, 1, 1)) & (lz >= io) & (oz + dz * t <= 0)
            hit = (board | stand) & (t > 1e-3) & (t < t_best) & gon[:, g].view(B, 1, 1)
            t_best = torch.where(hit, t, t_best)
            face = torch.where(dn > 0, GATE_FRONT, GATE_BACK)
            surf = torch.where(hit, torch.where(stand & ~board, STAND, face), surf)
            tu = torch.where(hit, ly + 3.1 * g, tu)
            tv = torch.where(hit, lz, tv)
            gid = torch.where(hit, g, gid)
        surf = torch.where(lens, surf, VOID)
        # shading: textures, per-surface and per-gate light, a soft light direction
        tex, tile = textures or self._textures(B)
        img = torch.zeros(B, 3, c.height, c.width, device=dev)
        coords = torch.stack([tu, tv], -1)
        for s in range(1, N_SURF):
            m = surf == s
            if not bool(m.any()):
                continue
            grid = _tri(coords / tile[:, s].view(B, 1, 1, 1))
            col = F.grid_sample(tex[:, s], grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            img = torch.where(m[:, None], col, img)
        g_rnd = torch.rand(B, gp.shape[1], generator=self.gen, device=dev)
        gate_light = 0.55 + 0.8 * g_rnd
        gl = torch.gather(gate_light, 1, gid.clamp_min(0).view(B, -1)).view_as(t_best)
        light = torch.where(gid >= 0, gl, 0.6 + 0.8 * torch.rand(B, 1, 1, generator=self.gen, device=dev))
        light = light * torch.where(surf == FLOOR, 0.7 + 0.5 * torch.rand(B, 1, 1, generator=self.gen, device=dev), torch.ones_like(light))
        img = img * light[:, None]
        # labels
        corners, cam_th = self._corners(scene, gp, gy, gs, o, R, K)
        n_c = corners.shape[1]
        dist = torch.linalg.norm(self._corner_world(gp, gy, gs) - o[:, None], dim=-1)
        u, v = corners[..., 0], corners[..., 1]
        inside = (u > 1) & (u < c.width - 2) & (v > 1) & (v < c.height - 2) & (cam_th < math.radians(c.max_theta_deg - 2))
        # occlusion: the nearest surface around the corner pixel must not be well in front of it
        ui, vi = u.round().long().clamp(1, c.width - 2), v.round().long().clamp(1, c.height - 2)
        dmin = torch.full_like(dist, 1e9)
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                idx = (vi + dv) * c.width + (ui + du)
                dmin = torch.minimum(dmin, torch.gather(t_best.view(B, -1), 1, idx))
        unhidden = dmin > dist - 0.05 - 0.02 * dist
        # edge-on boards are not labelled
        nrm = torch.stack([torch.cos(gy), torch.sin(gy), torch.zeros_like(gy)], -1)          # (B, G, 3)
        view = gp - o[:, None]
        cosv = (nrm * view).sum(-1).abs() / torch.linalg.norm(view, dim=-1).clamp_min(1e-6)
        facing = (cosv > c.edge_on_cos).repeat_interleave(8, 1)
        vis = inside & unhidden & facing & gon.repeat_interleave(8, 1)
        types, _ = corner_types(corners.view(B, -1, 8, 2).cpu().numpy())
        return {"image": img.clamp(0, 1), "depth": t_best, "surf": surf, "corners": corners,
                "types": torch.as_tensor(types.reshape(B, n_c), device=dev), "visible": vis, "K": K}

    def _corner_world(self, gp, gy, gs) -> torch.Tensor:
        c = self.cfg
        B, G = gy.shape
        sq = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]], device=self.dev, dtype=torch.float32)
        loc = torch.cat([sq * c.inner_half, sq * c.outer_half], 0)                         # (8, 2): (y, z)
        loc = loc[None, None] * gs[..., None, None]                                         # (B, G, 8, 2)
        right = torch.stack([-torch.sin(gy), torch.cos(gy), torch.zeros_like(gy)], -1)      # (B, G, 3)
        down = torch.tensor([0, 0, 1.0], device=self.dev)
        w = gp[:, :, None] + loc[..., 0:1] * right[:, :, None] + loc[..., 1:2] * down
        return w.reshape(B, G * 8, 3)

    def _corners(self, scene, gp, gy, gs, o, R, K):
        return self.project(self._corner_world(gp, gy, gs), o, R, K)
