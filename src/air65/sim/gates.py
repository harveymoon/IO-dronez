"""Gate passing for N simulated drones at once.

Each control step, the path from the previous position to the new one is checked against every
gate's plane. Crossing the next gate's opening in the flight direction counts as a pass. Crossing
any gate's board (inside the outer edge, outside the opening, or the opening of a gate that isn't
next, or a gate the wrong way) counts as a hit. The opening is shrunk by `margin` to allow for
the Air65's own size.
"""

from __future__ import annotations

import torch

from ..course import Course


class GateTracker:
    def __init__(self, course: Course, n: int, device, margin: float = 0.035) -> None:
        a = course.arrays()
        t = lambda k: torch.as_tensor(a[k], device=device)
        self.normal, self.right = t("normal"), t("right")                                # (G, 3)
        self.half_w, self.half_h = t("half_w") - margin, t("half_h") - margin           # (G,)
        outer = {s.name: s for s in course.shapes.values()}
        self.outer_w = torch.tensor([outer[g.shape].outer_w / 2 for g in course.gates], device=device)
        self.outer_h = torch.tensor([outer[g.shape].outer_h / 2 for g in course.gates], device=device)
        self.base_centre, self.base_corners = t("centre"), t("corners")                  # (G, 3), (G, 8, 3)
        self.g = len(course.gates)
        self.n, self.device = n, device
        self.offset = torch.zeros(n, self.g, 3, device=device)   # per-drone gate shift (randomisation)
        self.next = torch.zeros(n, dtype=torch.long, device=device)
        self.passed = torch.zeros(n, dtype=torch.long, device=device)   # gates passed this episode
        self.pass_offset = torch.zeros(n, device=device)   # last pass: 0 = dead centre, 1 = at the margin

    def reset(self, mask: torch.Tensor | None = None, next_gate=0, jitter_m: float = 0.0) -> None:
        """jitter_m: each gate of each reset drone moves by up to this much (uniform, x/y/z)."""
        m = torch.ones(self.n, dtype=torch.bool, device=self.device) if mask is None else mask
        self.next[m] = torch.as_tensor(next_gate, device=self.device).long()
        self.passed[m] = 0
        k = int(m.sum())
        self.offset[m] = (torch.rand(k, self.g, 3, device=self.device) * 2 - 1) * jitter_m

    @property
    def centre(self) -> torch.Tensor:
        return self.base_centre + self.offset                    # (N, G, 3)

    @property
    def corners(self) -> torch.Tensor:
        return self.base_corners + self.offset[:, :, None, :]    # (N, G, 8, 3)

    @property
    def laps(self) -> torch.Tensor:
        return self.passed // self.g

    def update(self, prev: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """prev, pos (N, 3). Returns (passed_now, hit_now) booleans (N,) and advances `next`."""
        rel0 = prev[:, None, :] - self.centre        # (N, G, 3)
        rel1 = pos[:, None, :] - self.centre
        d0 = (rel0 * self.normal).sum(-1)            # (N, G) signed distance along flight direction
        d1 = (rel1 * self.normal).sum(-1)
        crossed = (d0 < 0) != (d1 < 0)
        frac = (d0 / (d0 - d1).where(crossed, torch.ones_like(d0))).clamp(0, 1)
        hit_pt = rel0 + (rel1 - rel0) * frac[..., None]
        lat = (hit_pt * self.right).sum(-1).abs()
        vert = hit_pt[..., 2].abs()
        in_open = (lat <= self.half_w) & (vert <= self.half_h)
        in_board = (lat <= self.outer_w) & (vert <= self.outer_h)
        forward = d1 >= 0

        is_next = torch.nn.functional.one_hot(self.next, self.g).bool()
        good = crossed & in_open & forward & is_next
        passed_now = good.any(1)
        r = torch.maximum(lat / self.half_w, vert / self.half_h)                 # (N, G)
        self.pass_offset = torch.where(passed_now, (r * good).amax(1), self.pass_offset)
        # an opening crossed when it isn't the next gate is fine if it was well inside it (fly-through
        # of an earlier gate on the way round); only the board itself is a hit
        board = crossed & in_board & ~((lat <= self.half_w + 0.03) & (vert <= self.half_h + 0.03))
        hit_now = board.any(1)
        self.next = torch.where(passed_now, (self.next + 1) % self.g, self.next)
        self.passed = self.passed + passed_now.long()
        return passed_now, hit_now & ~passed_now

    def next_gate_corners(self, k: int = 0) -> torch.Tensor:
        """(N, 8, 3) world corners of the gate k after the next one (k = 0: the next gate)."""
        idx = (self.next + k) % self.g
        return self.corners[torch.arange(self.n, device=self.device), idx]

    def next_gate_centre(self, k: int = 0) -> torch.Tensor:
        idx = (self.next + k) % self.g
        return self.centre[torch.arange(self.n, device=self.device), idx]
