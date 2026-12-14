"""The course file: every gate's pose and corner geometry in one room frame, read by the detector
renderer, the estimator, the simulator and the policy.

Frames: room frame z down (floor at z = 0), the same as the simulator. Each gate is a flat board
standing upright; its own frame has x along the flight direction through the opening, y to the
right as seen when flying through, z down. The board's centre (of the opening) is at `position`;
`yaw_deg` turns the board about the vertical. Corners are listed clockwise as seen when
approaching: top-left, top-right, bottom-right, bottom-left (inner corners, then outer).

Gate board (chosen 2026-12-13): 600 mm square, 400 mm square opening, 6 mm sheet. Eight fit on a
1220 x 2440 mm sheet (four gates + four spares); the 100 mm border gives clear outer corners.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

COURSE_VERSION = 1


@dataclass
class GateShape:
    name: str = "board-600"
    inner_w: float = 0.40      # opening, metres
    inner_h: float = 0.40
    outer_w: float = 0.60      # board
    outer_h: float = 0.60
    thickness: float = 0.006

    def corners_local(self) -> np.ndarray:
        """(8, 3) in the gate frame: 4 inner then 4 outer, TL TR BR BL as seen when approaching."""
        def rect(w, h):
            return np.array([[0, -w / 2, -h / 2], [0, w / 2, -h / 2], [0, w / 2, h / 2], [0, -w / 2, h / 2]])
        return np.vstack([rect(self.inner_w, self.inner_h), rect(self.outer_w, self.outer_h)])


@dataclass
class Gate:
    id: int
    position: tuple[float, float, float]        # opening centre, room frame (z down: -1.0 = 1 m up)
    yaw_deg: float                              # flight direction through the gate, 0 = room +x
    shape: str = "board-600"
    measured: str = ""                          # how/when the pose was measured


@dataclass
class Course:
    name: str
    gates: list[Gate]
    shapes: dict[str, GateShape] = field(default_factory=lambda: {"board-600": GateShape()})
    laps: int = 10
    start: dict = field(default_factory=lambda: {"position": [0.0, 0.0, 0.0], "yaw_deg": 0.0})
    notes: str = ""
    version: int = COURSE_VERSION

    # ---- geometry ------------------------------------------------------------------------------

    def rotation(self, g: Gate) -> np.ndarray:
        c, s = math.cos(math.radians(g.yaw_deg)), math.sin(math.radians(g.yaw_deg))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def corners_world(self, g: Gate) -> np.ndarray:
        """(8, 3) corner positions in the room frame."""
        return self.shapes[g.shape].corners_local() @ self.rotation(g).T + np.asarray(g.position)

    def arrays(self) -> dict[str, np.ndarray]:
        """Stacked per-gate arrays for the simulator and estimator."""
        return {
            "centre": np.array([g.position for g in self.gates], dtype=np.float32),
            "normal": np.array([self.rotation(g)[:, 0] for g in self.gates], dtype=np.float32),  # flight dir
            "right": np.array([self.rotation(g)[:, 1] for g in self.gates], dtype=np.float32),
            "half_w": np.array([self.shapes[g.shape].inner_w / 2 for g in self.gates], dtype=np.float32),
            "half_h": np.array([self.shapes[g.shape].inner_h / 2 for g in self.gates], dtype=np.float32),
            "corners": np.array([self.corners_world(g) for g in self.gates], dtype=np.float32),
        }

    # ---- file ----------------------------------------------------------------------------------

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def from_dict(cls, d: dict) -> "Course":
        if d.get("version", 1) != COURSE_VERSION:
            raise ValueError(f"course version {d.get('version')} not supported")
        shapes = {k: GateShape(**v) for k, v in d.get("shapes", {}).items()} or {"board-600": GateShape()}
        gates = [Gate(**{**g, "position": tuple(g["position"])}) for g in d["gates"]]
        for g in gates:
            if g.shape not in shapes:
                raise ValueError(f"gate {g.id}: unknown shape {g.shape!r}")
        rest = {k: v for k, v in d.items() if k not in ("gates", "shapes")}
        return cls(gates=gates, shapes=shapes, **rest)

    @classmethod
    def load(cls, path: str | Path) -> "Course":
        return cls.from_dict(json.loads(Path(path).read_text()))


def oval_course(length: float = 4.0, width: float = 2.0, height: float = 1.0, name: str = "oval-4") -> Course:
    """Four gates on an oval, flown clockwise seen from above (yaw + is nose right in the z-down
    frame): a stand-in for the reference layout until the real course is measured. The start is on
    the floor 1 m behind gate 0, facing it."""
    L, W, z = length / 2, width / 2, -height
    gates = [Gate(0, (0.0, -W, z), 0.0), Gate(1, (L, 0.0, z), 90.0),
             Gate(2, (0.0, W, z), 180.0), Gate(3, (-L, 0.0, z), 270.0)]
    return Course(name, gates, start={"position": [-1.0, -W, 0.0], "yaw_deg": 0.0},
                  notes="synthetic placeholder layout")
