"""Render a grid of synthetic training frames with their corner labels drawn on.

  python tools/show_render.py [--clean] [--out render.png] [--n 12] [--seed 0]
"""
import argparse
import time

import cv2
import numpy as np
import torch

from air65.vision.artefacts import AnalogArtefacts
from air65.vision.render import Renderer, SceneSampler

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--clean", action="store_true", help="no analog artefacts")
ap.add_argument("--out", default="render.png")
a = ap.parse_args()
ren = Renderer(seed=a.seed)
smp = SceneSampler(ren.cfg, seed=a.seed)
art = AnalogArtefacts(seed=a.seed)
torch.cuda.synchronize(); t0 = time.perf_counter()
r = ren.render(smp.sample(a.n))
img = r["image"] if a.clean else art(r["image"])
torch.cuda.synchronize(); print(f"{a.n} frames in {1000 * (time.perf_counter() - t0):.0f} ms")
cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
tiles = []
for b in range(a.n):
    im = (img[b].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8).copy()
    for (u, v), t, ok in zip(r["corners"][b].cpu().numpy(), r["types"][b].cpu().numpy(), r["visible"][b].cpu().numpy()):
        if ok:
            cv2.circle(im, (int(round(u)), int(round(v))), 5 if t < 4 else 8, cols[t % 4], 1, cv2.LINE_AA)
    tiles.append(cv2.resize(im, (360, 240), interpolation=cv2.INTER_AREA))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(a.out, np.vstack(rows))
print("labels visible per frame:", r["visible"].sum(1).tolist())
