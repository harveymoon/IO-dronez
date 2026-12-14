"""Turn clean renders into something like the Air65's analog video, on the GPU, per frame random.

In order: motion blur, exposure/white balance/gamma, the analog chain (luma bandwidth, edge
enhancement, chroma bleed and shift, noise, row noise, line jitter, breakup dashes and bands,
dropped field), Betaflight OSD text, vignette. Strengths are drawn per frame so the detector sees
everything from a clean close-up to a breaking-up signal at the far end of the room.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_OSD_STRINGS = ["4.12V", "3.71V", "16.5V", "00:42", "01:13", "RSSI 87", "LQ 100", "0.4A", "123MAH", "ARM", "AIR",
                "ACRO", "-58DBM", "2:100", "  ", "BAT LOW", "THR 34", "D 0.3"]


def _osd_bank(n: int, w: int, h: int, seed: int) -> np.ndarray:
    """(n, 2, h, w): white glyph mask and black outline mask for random OSD layouts."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 2, h, w), np.float32)
    for i in range(n):
        fg = np.zeros((h, w), np.uint8)
        scale = rng.uniform(0.5, 0.8)
        for _ in range(rng.integers(2, 8)):
            txt = _OSD_STRINGS[rng.integers(len(_OSD_STRINGS))]
            x = int(rng.choice([rng.uniform(20, 120), rng.uniform(w / 2 - 60, w / 2 + 20), rng.uniform(w - 180, w - 60)]))
            y = int(rng.choice([rng.uniform(30, 70), rng.uniform(h - 50, h - 20), rng.uniform(80, h - 80)]))
            cv2.putText(fg, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 2, cv2.LINE_AA)
        if rng.random() < 0.6:                      # crosshair
            cx, cy = w // 2, h // 2
            cv2.line(fg, (cx - 14, cy), (cx + 14, cy), 255, 2)
            cv2.line(fg, (cx, cy - 6), (cx, cy + 6), 255, 2)
        if rng.random() < 0.3:                      # artificial horizon
            y = int(h / 2 + rng.uniform(-60, 60))
            cv2.line(fg, (w // 2 - 90, y), (w // 2 + 90, y + int(rng.uniform(-40, 40))), 255, 2)
        outline = cv2.dilate(fg, np.ones((5, 5), np.uint8))
        out[i, 0] = fg / 255.0
        out[i, 1] = (outline > 0) & (fg < 128)
    return out


def _blur_1d(x: torch.Tensor, sigma: torch.Tensor, dim: int, max_r: int = 8) -> torch.Tensor:
    """Per-sample gaussian blur along one image axis (grouped conv). x (B, C, H, W), sigma (B,)."""
    r = torch.arange(-max_r, max_r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (r[None] / sigma.clamp_min(1e-3)[:, None]) ** 2)
    k = k / k.sum(1, keepdim=True)                                            # (B, 2r+1)
    B, C, H, W = x.shape
    k = k.repeat_interleave(C, 0)                                             # (B*C, 2r+1)
    if dim == 3:
        xp = F.pad(x.reshape(1, B * C, H, W), (max_r, max_r, 0, 0), mode="replicate")
        out = F.conv2d(xp, k.view(B * C, 1, 1, -1), groups=B * C)
    else:
        xp = F.pad(x.reshape(1, B * C, H, W), (0, 0, max_r, max_r), mode="replicate")
        out = F.conv2d(xp, k.view(B * C, 1, -1, 1), groups=B * C)
    return out.view(B, C, H, W)


class AnalogArtefacts:
    def __init__(self, seed: int = 0, device: str = "cuda", width: int = 720, height: int = 480, strength: float = 1.0) -> None:
        """width/height: the size of the images it will get. Pixel-sized effects are scaled from
        the 720 x 480 analog frame, so it can work on downscaled renders."""
        self.dev = torch.device(device)
        self.g = torch.Generator(device=self.dev).manual_seed(seed + 7)
        self.s = width / 720.0
        bank = _osd_bank(48, 720, 480, seed)
        if (width, height) != (720, 480):
            bank = np.stack([[cv2.resize(m, (width, height), interpolation=cv2.INTER_AREA) for m in o] for o in bank])
        self.osd = torch.as_tensor(bank, device=self.dev)
        self.k = strength
        H, W = height, width
        v, u = torch.meshgrid(torch.linspace(-1, 1, H, device=self.dev), torch.linspace(-1, 1, W, device=self.dev), indexing="ij")
        self.base_grid = torch.stack([u, v], -1)                               # (H, W, 2)
        self.r2 = (u ** 2 * 1.0 + v ** 2 * 0.6)

    def _r(self, *s):
        return torch.rand(*s, generator=self.g, device=self.dev)

    def _n(self, *s):
        return torch.randn(*s, generator=self.g, device=self.dev)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        B, _, H, W = img.shape
        r, n, k, s = self._r, self._n, self.k, self.s
        x = img
        # motion blur along a random direction (symmetric, so corners stay put on average)
        length = torch.where(r(B) < 0.6, r(B) * 12 * k * s, torch.zeros(B, device=self.dev))   # px
        ang = r(B) * math.pi
        step = torch.stack([torch.cos(ang), torch.sin(ang)], -1) * length[:, None]          # px
        step = step / torch.tensor([W / 2, H / 2], device=self.dev)
        taps = 7
        acc = torch.zeros_like(x)
        for i in range(taps):
            off = (i / (taps - 1) - 0.5) * step
            grid = self.base_grid[None] + off[:, None, None]
            acc = acc + F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        x = acc / taps
        # exposure, white balance, gamma
        gain = torch.exp(n(B, 1, 1, 1) * 0.35 * k)
        wb = 1 + n(B, 3, 1, 1) * 0.07 * k
        gamma = torch.exp(n(B, 1, 1, 1) * 0.2 * k)
        x = (x * gain * wb).clamp(0, 1) ** gamma
        # to YUV
        Y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        U = (x[:, 2] - Y) * 0.492
        V = (x[:, 0] - Y) * 0.877
        Y, U, V = Y[:, None], U[:, None], V[:, None]
        # luma bandwidth (horizontal) and a little vertical softness, then edge enhancement
        Y = _blur_1d(Y, (0.4 + r(B) * 1.4 * k) * s, 3)
        Y = _blur_1d(Y, (0.3 + r(B) * 0.5 * k) * s, 2, max_r=3)
        sharp = r(B).view(B, 1, 1, 1) * 0.9 * k
        Y = Y + sharp * (Y - _blur_1d(Y, torch.full((B,), 2.0 * s, device=self.dev), 3))
        # chroma: low bandwidth, shifted, desaturated
        cs = (1.5 + r(B) * 4 * k) * s
        U, V = _blur_1d(U, cs, 3), _blur_1d(V, cs, 3)
        shift = r(B) * 4 * k * s / (W / 2)                                       # chroma delay, grid units
        cgrid = self.base_grid[None].repeat(B, 1, 1, 1)
        cgrid[..., 0] = cgrid[..., 0] - shift.view(B, 1, 1)
        UV = F.grid_sample(torch.cat([U, V], 1), cgrid, mode="bilinear", padding_mode="border", align_corners=True)
        U, V = UV[:, 0:1], UV[:, 1:2]
        sat = (0.6 + r(B) * 0.7).view(B, 1, 1, 1)
        U, V = U * sat, V * sat
        # noise: per-pixel, per-row
        sig = (r(B) ** 2 * 0.09 * k).view(B, 1, 1, 1)
        Y = Y + sig * n(B, 1, H, W)
        U = U + sig * 0.7 * n(B, 1, H, W)
        V = V + sig * 0.7 * n(B, 1, H, W)
        Y = Y + (r(B) * 0.03 * k).view(B, 1, 1, 1) * n(B, 1, H, 1)
        # breakup: sparkle dashes and noisy bands
        bad = (r(B) < 0.2 * k).view(B, 1, 1, 1).float()
        dash = (r(B, 1, H, W // 16) < 0.004).float()
        dash = F.interpolate(dash, size=(H, W), mode="nearest") * (r(B, 1, H, W) < 0.8).float()
        Y = Y + bad * dash * torch.sign(n(B, 1, H, 1)) * 0.8
        band_on = (r(B) < 0.06 * k).view(B, 1, 1, 1)
        rows = torch.arange(H, device=self.dev).view(1, 1, H, 1)
        y0 = (r(B) * H).view(B, 1, 1, 1)
        band = band_on & (rows >= y0) & (rows < y0 + (10 + r(B).view(B, 1, 1, 1) * 60) * s)
        Y = torch.where(band, Y * 0.5 + 0.5 * r(B, 1, H, W), Y)
        # back to RGB
        x = torch.cat([Y + V / 0.877, Y - 0.395 * U - 0.581 * V, Y + U / 0.492], 1)
        # line jitter (sync wobble)
        jit = torch.cumsum(n(B, H) * 0.25, 1)
        jit = (jit - jit.mean(1, keepdim=True)) * (r(B, 1) < 0.5 * k).float() * 0.5 * s
        grid = self.base_grid[None].repeat(B, 1, 1, 1)
        grid[..., 0] = grid[..., 0] + (jit / (W / 2))[:, :, None]
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        # dropped field: line doubling
        dbl = r(B) < 0.25 * k
        if bool(dbl.any()):
            x[dbl, :, 1::2] = x[dbl, :, 0::2][..., :H // 2, :]
        # OSD
        use = r(B) < 0.7
        idx = (r(B) * len(self.osd)).long()
        o = self.osd[idx]
        fg, ol = o[:, 0:1] * use.view(B, 1, 1, 1), o[:, 1:2] * use.view(B, 1, 1, 1)
        x = x * (1 - ol) * (1 - fg) + fg * 0.95
        # vignette
        x = x * (1 - (r(B) * 0.5 * k).view(B, 1, 1, 1) * self.r2)
        return x.clamp(0, 1)
