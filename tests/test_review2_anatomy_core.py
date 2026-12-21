"""Second review (9 December 2026), anatomy core: defects found on the CPU."""

import numpy as np

from cardioforger.anatomy.vessel_graph import Vessel, VesselGraph


def _line_graph(position):
    n = len(position)
    return VesselGraph(
        position,
        np.ones(n, np.float32),
        np.full(n, 0.5, np.float32),
        np.arange(-1, n - 1, dtype=np.int32),
        np.zeros(n, np.int16),
        np.zeros(n, np.uint8),
        (Vessel("a", "aorta"),),
    )


def test_graph_copies_the_arrays_it_is_given():
    """The graph is immutable: it neither freezes nor aliases the caller's arrays."""
    position = np.zeros((3, 3), np.float32)
    position[:, 0] = [0.0, 1.0, 2.0]
    graph = _line_graph(position)
    position[0, 0] = 5.0  # the caller's array stays the caller's
    assert graph.position_mm[0, 0] == 0.0
    assert not np.shares_memory(position, graph.position_mm)
    assert not graph.position_mm.flags.writeable


class _CylinderLayer:
    """Analytic lumen of a straight aorta along z (radius 4 mm), the layer interface on the CPU."""

    def distance(self, points):
        import types

        import torch

        from cardioforger.anatomy.vessel_graph import SYSTEMS

        p = torch.as_tensor(points)
        out = torch.full((len(p), len(SYSTEMS)), 1e3)
        out[:, SYSTEMS.index("aorta")] = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - 4.0
        return types.SimpleNamespace(distance=out)


def test_vessel_flow_refuses_a_clock_or_flows_it_cannot_interpolate():
    import pytest

    from cardioforger.anatomy import vessel_flow as vf
    from cardioforger.anatomy.vessel_graph import Port

    position = np.zeros((4, 3))
    position[:, 2] = np.arange(4) * 10.0
    graph = _line_graph(position).replace(ports=[Port("aortic", 0, (0, 0, -1), 1.0, 30.0)])
    t, q = np.linspace(0.0, 1.0, 5), np.zeros((5, 8))
    q[:, 0] = 1e-4
    record, _ = vf.record_from_flows(graph, _CylinderLayer(), t, q, bindings={}, device="cpu")
    assert np.isfinite(record.port_flow_at(0.3)).all()  # legal input still builds
    nan = q.copy()
    nan[2, 3] = np.nan
    for bad_t, bad_q in (
        (t[:1], q[:1]),  # one instant
        (np.array([0.0, 0.5, 0.5, 0.9, 1.0]), q),  # repeated instant: division by zero
        (t[::-1], q),  # decreasing
        (np.where(t == 0.5, np.nan, t), q),
        (t, q[:, :7]),  # a port missing
        (t, nan),
    ):
        with pytest.raises(ValueError):
            vf.record_from_flows(graph, _CylinderLayer(), bad_t, bad_q, bindings={}, device="cpu")
