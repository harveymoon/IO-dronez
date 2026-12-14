import numpy as np
import pytest

from air65.course import Course, GateShape, oval_course


def test_roundtrip_and_corners(tmp_path):
    c = oval_course()
    c.save(tmp_path / "c.json")
    d = Course.load(tmp_path / "c.json")
    assert [g.position for g in d.gates] == [g.position for g in c.gates]
    corners = d.corners_world(d.gates[1])            # gate 1 faces +y (yaw 90)
    assert corners.shape == (8, 3)
    assert np.allclose(corners[:, 1], d.gates[1].position[1])   # board lies in a plane y = const
    inner = corners[:4]
    assert np.isclose(np.ptp(inner[:, 0]), 0.40) and np.isclose(np.ptp(inner[:, 2]), 0.40)
    # top corners are above (smaller z) the bottom ones
    assert inner[0, 2] < inner[3, 2]


def test_unknown_shape_rejected():
    import json
    data = json.loads(oval_course().to_json())
    data["gates"][0]["shape"] = "nope"
    with pytest.raises(ValueError):
        Course.from_dict(data)


torch = pytest.importorskip("torch")


def test_gate_tracker_pass_miss_hit():
    from air65.sim.gates import GateTracker
    c = oval_course()
    g0 = np.array(c.gates[0].position)             # faces +x
    tr = GateTracker(c, 4, "cpu")
    prev = torch.tensor(np.stack([g0 + [-0.1, 0, 0],          # through the middle -> pass
                                  g0 + [-0.1, 0.3, 0],        # through the board -> hit
                                  g0 + [-0.1, 0.8, 0],        # outside the board -> nothing
                                  g0 + [0.1, 0, 0]]), dtype=torch.float32)   # backwards -> not a pass
    pos = prev + torch.tensor([[0.2, 0, 0]] * 3 + [[-0.2, 0, 0]])
    passed, hit = tr.update(prev, pos)
    assert passed.tolist() == [True, False, False, False]
    assert hit.tolist() == [False, True, False, False]
    assert tr.next.tolist() == [1, 0, 0, 0]
    assert tr.passed.tolist() == [1, 0, 0, 0]


def test_full_lap_counts():
    from air65.sim.gates import GateTracker
    c = oval_course()
    tr = GateTracker(c, 1, "cpu")
    for g in c.gates:
        ctr, nrm = np.array(g.position), c.rotation(g)[:, 0]
        tr.update(torch.tensor(np.array([ctr - 0.1 * nrm]), dtype=torch.float32),
                  torch.tensor(np.array([ctr + 0.1 * nrm]), dtype=torch.float32))
    assert tr.laps.item() == 1 and tr.next.item() == 0
