"""The clearing result is recorded as the readback measures it (true layer, 0.5 mm samples)."""

from types import SimpleNamespace

import numpy as np

from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

BUMP_MM = np.array([0.05, 2.5, 0.0])


def _network():
    def edge(name, up, down, a, b):
        points = np.linspace(a, b, int(np.linalg.norm(np.subtract(b, a)) / 0.25e-3) + 1)
        return Segment(
            name, name, name, "coronary_artery", up, down, points, np.full(len(points), 4e-4),
            2.7e-4, "synthetic",
        )  # fmt: skip

    ends = {
        "left_ostium": np.array([-10e-3, 0, 0]),
        "J": np.zeros(3),
        "A": np.array([10e-3, 0, 0]),
        "B": np.array([0, 8e-3, 0]),
    }
    edges = {
        "parent.1": edge("parent.1", "left_ostium", "J", ends["left_ostium"], ends["J"]),
        "parent.2": edge("parent.2", "J", "A", ends["J"], ends["A"]),
        "branch": edge("branch", "J", "B", ends["J"], ends["B"]),
    }
    return VascularNetwork({k: Junction(k, v, k) for k, v in ends.items()}, edges, {}).validate()


def _samples(layer, positions, step_m):
    out = []
    for edge in layer.network.segments.values():
        pts = np.asarray(edge.points_m)
        plen = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = np.arange(0.0, plen[-1] + 1e-9, step_m)
        points = np.stack([np.interp(s, plen, pts[:, k]) for k in range(3)], 1)
        out.append((points, s / plen[-1]))
    return out


def _clearance(points_m):
    d = np.asarray(points_m) * 1e3 - BUMP_MM
    r = np.linalg.norm(d, axis=1)
    return r - 0.35, d / np.maximum(r, 1e-9)[:, None]


def _height(points):
    return np.full(len(points), 100.0), np.zeros((len(points), 3))


def test_the_final_measurement_names_the_sample_the_readback_would_refuse(monkeypatch):
    monkeypatch.setattr(C, "_tube_samples", _samples)
    network = _network()
    record = C.final_measurement(SimpleNamespace(network=network), [None], [_clearance])
    assert record["samples_inside_native"] > 0 and record["segment"] == "branch"
    assert record["frame"] == 0 and abs(record["arc_mm"] - 2.5) < 0.3
    assert record["clearance_mm"] < -0.2 and record["step_mm"] == 0.5
    assert record["deficit_mm"] == C.CLEARANCE_MARGIN_MM - record["clearance_mm"]


def test_clear_native_ends_with_the_measurement_of_its_returned_network(monkeypatch):
    monkeypatch.setattr(C, "_tube_samples", _samples)
    network, summary = C.clear_native(
        _network(), lambda net: SimpleNamespace(network=net), [None], [_clearance], _height
    )
    final = summary["final_measurement"]
    again = C.final_measurement(SimpleNamespace(network=network), [None], [_clearance])
    assert final == again
    # the clearing's own deficit (predicted layers, 1 mm samples) is not the readback's number
    assert set(summary) >= {"rounds_iterations", "worst_deficit_mm_by_iteration"}


def test_a_clear_tube_has_no_sample_inside_and_no_deficit(monkeypatch):
    monkeypatch.setattr(C, "_tube_samples", _samples)

    def far(points_m):
        return np.full(len(points_m), 5.0), np.tile([0.0, 0.0, 1.0], (len(points_m), 1))

    record = C.final_measurement(SimpleNamespace(network=_network()), [None], [far])
    assert record["samples_inside_native"] == 0 and record["deficit_mm"] == 0.0
