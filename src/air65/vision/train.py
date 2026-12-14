"""Train the gate-corner detector on synthetic frames.

  python -m air65.vision.train --steps 20000 --label det-v1

Clean scenes are rendered at 720 x 480 (anti-aliased by the downscale), kept in a GPU buffer at
the network's 384 x 256, and refreshed a batch at a time. Every training sample takes a frame
from the buffer, a random mirror and a fresh draw of analog artefacts, so each render is seen
several ways. A fixed validation set (own seed, artefacts included) scores the detector:
precision and recall at 6 px with the right corner type, median pixel error, and inference time.
Writes runs/<stamp>_<label>/: config.json, metrics.csv, detector.pt (best), detector_last.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..timing import set_console_title
from .artefacts import AnalogArtefacts
from .corners import N_TYPES
from .detector import IN_H, IN_W, CornerNet, decode, loss_fn, make_targets, preprocess
from .render import RenderConfig, Renderer, SceneSampler

FRAME_WH = (720, 480)
MIRROR_TYPE = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])


def render_batch(ren: Renderer, smp: SceneSampler, B: int) -> dict[str, torch.Tensor]:
    r = ren.render(smp.sample(B))
    img = F.interpolate(r["image"], size=(IN_H, IN_W), mode="area")
    return {"img": (img * 255).round().to(torch.uint8), "corners": r["corners"], "types": r["types"].long(),
            "visible": r["visible"]}


class Buffer:
    def __init__(self, ren, smp, size: int, chunk: int) -> None:
        self.ren, self.smp, self.size, self.chunk = ren, smp, size, chunk
        parts = [render_batch(ren, smp, chunk) for _ in range(size // chunk)]
        self.data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        self.next = 0

    def refresh(self) -> None:
        new = render_batch(self.ren, self.smp, self.chunk)
        sl = slice(self.next, self.next + self.chunk)
        for k in self.data:
            self.data[k][sl] = new[k]
        self.next = (self.next + self.chunk) % self.size

    def sample(self, B: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (B,), generator=gen, device=self.data["img"].device)
        return {k: v[idx] for k, v in self.data.items()}


def mirror(batch: dict, flip: torch.Tensor) -> dict:
    out = dict(batch)
    f = flip.view(-1, 1, 1, 1)
    out["img"] = torch.where(f, batch["img"].flip(-1), batch["img"])
    c = batch["corners"].clone()
    c[..., 0] = torch.where(flip[:, None], FRAME_WH[0] - 1 - c[..., 0], c[..., 0])
    out["corners"] = c
    out["types"] = torch.where(flip[:, None], MIRROR_TYPE.to(c.device)[batch["types"]], batch["types"])
    return out


@torch.no_grad()
def evaluate(net, val: list[dict], thresh: float = 0.3, tol_px: float = 6.0) -> dict:
    net.eval()
    tp = fp = fn = 0
    errs = []
    for vb in val:
        hm, off = net(preprocess(vb["img"]))
        dets = decode(hm, off, FRAME_WH, thresh)
        for b, det in enumerate(dets):
            vis = vb["visible"][b].cpu().numpy()
            gt = vb["corners"][b].cpu().numpy()[vis]
            gtt = vb["types"][b].cpu().numpy()[vis]
            used = np.zeros(len(gt), bool)
            for d in det[np.argsort(-det[:, 3])]:
                cand = np.nonzero((gtt == d[2]) & ~used)[0]
                if len(cand):
                    dist = np.linalg.norm(gt[cand] - d[:2], axis=1)
                    j = int(np.argmin(dist))
                    if dist[j] <= tol_px:
                        used[cand[j]] = True
                        tp += 1
                        errs.append(dist[j])
                        continue
                fp += 1
            fn += int((~used).sum())
    net.train()
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "median_err_px": float(np.median(errs)) if errs else float("nan"),
            "p90_err_px": float(np.percentile(errs, 90)) if errs else float("nan"), "fp_per_frame": fp / sum(len(v["img"]) for v in val)}


def time_inference(net, n: int = 200) -> float:
    m = CornerNet(net.width).cuda().eval().half().to(memory_format=torch.channels_last)
    m.load_state_dict(net.state_dict())
    x = torch.randn(1, 3, IN_H, IN_W, device="cuda").half().contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            hm, off = m(x)
            decode(hm, off, FRAME_WH)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32, help="network width")
    ap.add_argument("--buffer", type=int, default=3072, help="clean frames kept on the GPU")
    ap.add_argument("--refresh-every", type=int, default=8, help="render a new chunk every N steps")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--val", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--label", default="det")
    a = ap.parse_args(argv)
    if os.name == "nt":
        set_console_title(f"Air65 detector training {a.label}")
    torch.manual_seed(a.seed)
    out = Path(a.runs) / (time.strftime("%Y-%m-%d_%H%M%S") + "_" + a.label)
    out.mkdir(parents=True)
    cfg = RenderConfig()
    (out / "config.json").write_text(json.dumps({"args": vars(a), "render": cfg.__dict__}, indent=2, default=str))

    # validation: own seeds for scenes, cameras and artefacts
    vren, vsmp = Renderer(cfg, seed=10_000 + a.seed), SceneSampler(cfg, seed=10_000 + a.seed)
    vart = AnalogArtefacts(seed=10_000 + a.seed, width=IN_W, height=IN_H)
    val = []
    for _ in range(a.val // 32):
        vb = render_batch(vren, vsmp, 32)
        vb["img"] = vart(vb["img"].float() / 255)
        val.append(vb)
    ren, smp = Renderer(cfg, seed=a.seed), SceneSampler(cfg, seed=a.seed)
    art = AnalogArtefacts(seed=a.seed, width=IN_W, height=IN_H)
    t0 = time.perf_counter()
    buf = Buffer(ren, smp, a.buffer, a.chunk)
    print(f"buffer of {a.buffer} frames rendered in {time.perf_counter() - t0:.0f} s", flush=True)

    net = CornerNet(a.width).cuda().to(memory_format=torch.channels_last)
    net.width = a.width
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    best = -1.0
    log = open(out / "metrics.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "time_s", "loss", "hm", "off", "precision", "recall", "f1", "median_err_px", "p90_err_px", "fp_per_frame"])
    run_l = {"loss": 0.0, "hm": 0.0, "off": 0.0}
    t_start = time.perf_counter()
    for step in range(1, a.steps + 1):
        if step % a.refresh_every == 0:
            buf.refresh()
        b = buf.sample(a.batch, gen)
        b = mirror(b, torch.rand(a.batch, generator=gen, device="cuda") < 0.5)
        x = art(b["img"].float() / 255)
        tgt = make_targets(b["corners"], b["types"], b["visible"], FRAME_WH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm, off = net(preprocess(x).contiguous(memory_format=torch.channels_last))
        loss, parts = loss_fn(hm, off, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        run_l["loss"] += float(loss)
        run_l["hm"] += parts["hm"]
        run_l["off"] += parts["off"]
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate(net, val)
            f1 = 2 * m["precision"] * m["recall"] / max(m["precision"] + m["recall"], 1e-9)
            el = time.perf_counter() - t_start
            avg = {k: v / a.eval_every for k, v in run_l.items()}
            run_l = {k: 0.0 for k in run_l}
            w.writerow([step, round(el), round(avg["loss"], 4), round(avg["hm"], 4), round(avg["off"], 4),
                        round(m["precision"], 4), round(m["recall"], 4), round(f1, 4), round(m["median_err_px"], 2),
                        round(m["p90_err_px"], 2), round(m["fp_per_frame"], 3)])
            log.flush()
            print(f"step {step:6d} {el:6.0f}s loss {avg['loss']:.3f} | val P {m['precision']:.3f} R {m['recall']:.3f} "
                  f"F1 {f1:.3f} err {m['median_err_px']:.2f}/{m['p90_err_px']:.2f}px fp/frame {m['fp_per_frame']:.2f}", flush=True)
            ck = {"model": net.state_dict(), "width": a.width, "step": step, "metrics": m, "render": cfg.__dict__}
            torch.save(ck, out / "detector_last.pt")
            if f1 > best:
                best = f1
                torch.save(ck, out / "detector.pt")
    ms = time_inference(net)
    print(f"inference + decode: {ms:.2f} ms/frame (fp16, batch 1)")
    (out / "summary.json").write_text(json.dumps({"best_f1": best, "inference_ms": ms}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
