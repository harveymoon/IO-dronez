"""Corner types as a camera can see them.

A detector cannot know which physical corner it sees (from behind a gate its top-left corner is
on the right). So a corner's type is defined by the image: around its gate's projected opening,
the inner corners are typed 0-3 = top-left, top-right, bottom-right, bottom-left, going round
the gate in the image; each outer corner takes its inner partner's type + 4 (it lies on the same
diagonal). The detector is trained on these labels, and the estimator predicts them from its own
pose estimate the same way, so both sides agree.

Near 45 degrees of roll two assignments are almost equally good; `alt` gives the second one so a
matcher can accept either.
"""

from __future__ import annotations

import numpy as np

N_TYPES = 8
TYPE_NAMES = ["in-TL", "in-TR", "in-BR", "in-BL", "out-TL", "out-TR", "out-BR", "out-BL"]
_START = np.radians(-135.0)          # image angle (v down) of a top-left corner


def corner_types(uv: np.ndarray, ambiguous_deg: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """uv: (..., 8, 2) projected corners of gates (4 inner then 4 outer, cyclic order as in the
    course file). Returns (types, alt) as int arrays (..., 8); alt is -1 where unambiguous."""
    uv = np.asarray(uv, dtype=np.float64)
    shp = uv.shape[:-2]
    uv = uv.reshape(-1, 8, 2)
    inner = uv[:, :4]
    d = inner - inner.mean(axis=1, keepdims=True)
    ang = np.arctan2(d[..., 1], d[..., 0])                                   # (n, 4)
    x, y = inner[..., 0], inner[..., 1]
    area = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)            # >0: image-clockwise
    step = np.where(area >= 0, 1, -1)                                        # course order vs image order
    dist = np.abs((ang - _START + np.pi) % (2 * np.pi) - np.pi)              # (n, 4)
    order = np.argsort(dist, axis=1)
    best, second = order[:, 0], order[:, 1]
    k = np.arange(4)

    def assign(start):
        # corner index (start + step*j) mod 4 gets type j  ->  type of index i = step*(i - start) mod 4
        return (step[:, None] * (k[None, :] - start[:, None])) % 4

    t = assign(best)
    t2 = assign(second)
    gap = np.degrees(np.take_along_axis(dist, second[:, None], 1) - np.take_along_axis(dist, best[:, None], 1))[:, 0]
    alt = np.where((gap < 2 * ambiguous_deg)[:, None], t2, -1)
    types = np.concatenate([t, t + 4], axis=1)
    alts = np.concatenate([alt, np.where(alt >= 0, alt + 4, -1)], axis=1)
    return types.reshape(*shp, 8), alts.reshape(*shp, 8)
