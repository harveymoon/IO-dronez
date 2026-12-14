"""Gate-corner detector: a small encoder-decoder that outputs one heatmap per corner type plus a
sub-cell offset, CenterNet style.

Input: the 720 x 480 frame resized to 384 x 256 (RGB, 0-1). Output at 1/2 of that (192 x 128,
3.75 px of the original frame per cell): 8 corner-type heatmaps (logits) and 2 offset channels.
Detections come back in original-frame pixels as (n, 3) [u, v, type] plus scores, the format the
estimator's `frame()` takes.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corners import N_TYPES

IN_W, IN_H = 384, 256
STRIDE = 2                       # output cell = 2 input pixels


def _cbr(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = _cbr(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class CornerNet(nn.Module):
    def __init__(self, w: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(_cbr(3, w, 2), _cbr(w, w))                       # /2
        self.s2 = nn.Sequential(_cbr(w, 2 * w, 2), _Res(2 * w), _Res(2 * w))      # /4
        self.s3 = nn.Sequential(_cbr(2 * w, 4 * w, 2), _Res(4 * w), _Res(4 * w))  # /8
        self.s4 = nn.Sequential(_cbr(4 * w, 4 * w, 2), _Res(4 * w), _Res(4 * w))  # /16
        self.l3 = nn.Conv2d(4 * w, 4 * w, 1)
        self.l2 = nn.Conv2d(2 * w, 4 * w, 1)
        self.l1 = nn.Conv2d(w, 2 * w, 1)
        self.d3, self.d2, self.d1 = _cbr(4 * w, 4 * w), _cbr(4 * w, 2 * w), _cbr(2 * w, 2 * w)
        self.u2 = nn.Conv2d(2 * w, 2 * w, 1)
        self.head_hm = nn.Sequential(_cbr(2 * w, w), nn.Conv2d(w, N_TYPES, 1))
        self.head_off = nn.Sequential(_cbr(2 * w, w), nn.Conv2d(w, 2, 1))
        nn.init.constant_(self.head_hm[-1].bias, -4.6)                           # start near p = 0.01

    def forward(self, x):
        x1 = self.stem(x)
        x2 = self.s2(x1)
        x3 = self.s3(x2)
        x4 = self.s4(x3)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d3(up(x4, x3) + self.l3(x3))
        y = self.d2(up(y, x2) + self.l2(x2))
        y = self.d1(up(self.u2(y), x1) + self.l1(x1))
        return self.head_hm(y), self.head_off(y)


def preprocess(img: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) RGB 0-1 at any size -> network input (B, 3, IN_H, IN_W)."""
    if img.shape[-2:] != (IN_H, IN_W):
        img = F.interpolate(img, size=(IN_H, IN_W), mode="area")
    return (img - 0.45) / 0.25


# ---- targets and loss ----------------------------------------------------------------------------

def make_targets(corners: torch.Tensor, types: torch.Tensor, visible: torch.Tensor, frame_wh: tuple[int, int],
                 sigma: float = 1.0) -> dict[str, torch.Tensor]:
    """Labels in frame pixels -> heatmap (B, 8, h, w), offset (B, 2, h, w), positive mask (B, h, w)."""
    B, N, _ = corners.shape
    dev = corners.device
    h, w = IN_H // STRIDE, IN_W // STRIDE
    sx, sy = w / frame_wh[0], h / frame_wh[1]
    c = (corners + 0.5) * torch.tensor([sx, sy], device=dev) - 0.5              # cell coordinates (centres at ints)
    ci = c.round()
    ok = visible & (ci[..., 0] >= 0) & (ci[..., 0] < w) & (ci[..., 1] >= 0) & (ci[..., 1] < h)
    # gaussians splatted in a window around each label, max-combined per type
    r = int(math.ceil(3 * sigma))
    oy, ox = torch.meshgrid(torch.arange(-r, r + 1, device=dev), torch.arange(-r, r + 1, device=dev), indexing="ij")
    ox, oy = ox.reshape(-1), oy.reshape(-1)
    px = ci[..., 0:1].long() + ox                                                # (B, N, K)
    py = ci[..., 1:2].long() + oy
    val = torch.exp(-(ox ** 2 + oy ** 2).float() / (2 * sigma ** 2)).expand_as(px)
    inb = ok[..., None] & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    bi = torch.arange(B, device=dev).view(B, 1, 1).expand_as(px)
    ti = types.long().clamp(0, N_TYPES - 1)[..., None].expand_as(px)
    flat = ((bi * N_TYPES + ti) * h + py.clamp(0, h - 1)) * w + px.clamp(0, w - 1)
    hm = torch.zeros(B * N_TYPES * h * w, device=dev)
    hm.scatter_reduce_(0, flat[inb], val[inb], reduce="amax")
    hm = hm.view(B, N_TYPES, h, w)
    off = torch.zeros(B, 2, h, w, device=dev)
    pos = torch.zeros(B, h, w, dtype=torch.bool, device=dev)
    b_idx, n_idx = torch.nonzero(ok, as_tuple=True)
    xi, yi = ci[b_idx, n_idx, 0].long(), ci[b_idx, n_idx, 1].long()
    off[b_idx, :, yi, xi] = (c[b_idx, n_idx] - ci[b_idx, n_idx])
    pos[b_idx, yi, xi] = True
    return {"hm": hm, "off": off, "pos": pos}


def loss_fn(hm_logit: torch.Tensor, off: torch.Tensor, tgt: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
    """CenterNet focal loss on the heatmaps + L1 on offsets at the positive cells."""
    p = torch.sigmoid(hm_logit.float()).clamp(1e-4, 1 - 1e-4)
    gt = tgt["hm"]
    is_pos = gt > 0.999
    pos_l = -torch.log(p) * (1 - p) ** 2 * is_pos
    neg_l = -torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * ~is_pos
    n_pos = is_pos.sum().clamp_min(1)
    l_hm = (pos_l.sum() + neg_l.sum()) / n_pos
    m = tgt["pos"][:, None].expand_as(off)
    l_off = (F.l1_loss(off.float(), tgt["off"], reduction="none") * m).sum() / (2 * tgt["pos"].sum().clamp_min(1))
    return l_hm + l_off, {"hm": float(l_hm.detach()), "off": float(l_off.detach())}


# ---- decoding ------------------------------------------------------------------------------------

def decode(hm_logit: torch.Tensor, off: torch.Tensor, frame_wh: tuple[int, int], thresh: float = 0.3,
           top_k: int = 64) -> list[np.ndarray]:
    """-> per image an array (n, 4): u, v (frame pixels), type, score."""
    B, T, h, w = hm_logit.shape
    p = torch.sigmoid(hm_logit.float())
    peak = (p == F.max_pool2d(p, 3, 1, 1)) & (p > thresh)
    out = []
    sx, sy = frame_wh[0] / w, frame_wh[1] / h
    for b in range(B):
        t, y, x = torch.nonzero(peak[b], as_tuple=True)
        s = p[b, t, y, x]
        if len(s) > top_k:
            keep = torch.topk(s, top_k).indices
            t, y, x, s = t[keep], y[keep], x[keep], s[keep]
        u = (x.float() + off[b, 0, y, x].float() + 0.5) * sx - 0.5
        v = (y.float() + off[b, 1, y, x].float() + 0.5) * sy - 0.5
        out.append(torch.stack([u, v, t.float(), s], 1).cpu().numpy())
    return out


class Detector:
    """Inference wrapper: BGR uint8 frames in (any size), detections out in that frame's pixels."""

    def __init__(self, path: str, device: str = "cuda", half: bool = True, thresh: float = 0.3) -> None:
        ck = torch.load(path, map_location=device)
        self.net = CornerNet(ck.get("width", 32)).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.dev, self.half, self.thresh = torch.device(device), half and device.startswith("cuda"), thresh
        if self.half:
            self.net = self.net.half()
        self.net = self.net.to(memory_format=torch.channels_last)
        self.last_ms = 0.0

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        x = torch.from_numpy(bgr).to(self.dev, non_blocking=True).permute(2, 0, 1)[None].flip(1)
        x = preprocess(x.float() / 255.0)
        x = x.half() if self.half else x
        hm, off = self.net(x.contiguous(memory_format=torch.channels_last))
        det = decode(hm, off, (W, H), self.thresh)[0]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return det
