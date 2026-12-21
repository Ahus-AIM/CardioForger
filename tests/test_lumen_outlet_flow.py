"""Outlet flux of a heart stage with the aortic lumen coupling: valve flow minus storage rate."""

import numpy as np
import pytest

from cardioforger.core.artifacts import artifact_root
from cardioforger.flow.connected_flow_geometry import (
    LUMEN_VOLUME_TOLERANCE_M3,
    lumen_outlet_flows,
)

CT = artifact_root() / "cardiac"
WHOLE_RUN = CT / "ct-whole-model/heart/full-beat"
WHOLE_CASE = CT / "ct-whole-model/heart/stiffened/250/launch-prepared/mechanics/case.npz"
WHOLE_BOUNDARY = CT / "ct-whole-model/heart/valves/coarse-flow.npz"
HEART_ONLY_RUN = CT / "ct-v5-startup/v5-fix/full-beat-3beat"
HEART_ONLY_CASE = CT / "ct-v5-startup/v5-fix/preparation/250/launch-prepared/mechanics/case.npz"
HEART_ONLY_BOUNDARY = CT / "ct-v5-startup/v5-fix/valves/coarse-flow.npz"


def _series():
    t = np.arange(0, 0.8, 0.002)
    volume_ml = 180 + 12 * np.sin(2 * np.pi * t / 0.8)
    rate_m3_s = 12e-6 * 2 * np.pi / 0.8 * np.cos(2 * np.pi * t / 0.8)
    flows = [np.array([4e-4 * max(np.sin(np.pi * x / 0.35), 0), 1e-4, 2e-4]) for x in t]
    return t, volume_ml, rate_m3_s, flows


def test_outlet_is_valve_flow_minus_the_central_difference_storage_rate():
    t, volume_ml, rate, flows = _series()
    out, storage = lumen_outlet_flows(flows, t, list(volume_ml))
    # central differences: a sine sampled at 2 ms is accurate to (h w)^2 / 6 = 4e-5 relative
    # (analytic truncation error of the scheme, not a tolerance on data)
    assert np.allclose(storage[1:-1], rate[1:-1], rtol=0, atol=1e-4 * abs(rate).max())
    for before, after, q in zip(flows, out, storage, strict=True):
        assert after[0] == pytest.approx(before[0] - q, abs=1e-18)
        assert np.array_equal(after[1:], before[1:])  # mitral and venous columns untouched
    assert sum(a[0] - b[0] for a, b in zip(out, flows, strict=True)) * 0.002 == pytest.approx(
        0.0, abs=2e-9
    )  # periodic storage: no net volume over the beat


def test_without_the_field_the_flows_are_returned_unchanged():
    t, _, _, flows = _series()
    out, storage = lumen_outlet_flows(flows, t, [None] * len(t))
    assert out is flows and storage is None


def test_a_partly_missing_field_is_refused():
    t, volume_ml, _, flows = _series()
    values = list(volume_ml)
    values[7] = None
    with pytest.raises(ValueError, match="missing at some frames"):
        lumen_outlet_flows(flows, t, values)


def test_tolerance_is_a_hundredth_of_a_millilitre():
    assert pytest.approx(1e-8) == LUMEN_VOLUME_TOLERANCE_M3


def test_coupled_replay_retains_the_moving_interior_of_the_native_outlet(monkeypatch):
    from types import SimpleNamespace

    from cardioforger.flow import connected_flow_geometry as geometry

    points = (
        np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [1.5, 1.5, 1.5], [0, 0, -4]]) / 100
    )
    inlet = np.array([[0, 1, 2]])
    wall = np.array([[0, 1, 3]])
    ostium = np.array([[2, 0, 3]])
    outlet = np.array([[1, 2, 4], [2, 3, 4], [3, 1, 4]])
    lv = np.concatenate((inlet, [[0, 5, 1], [1, 5, 2], [2, 5, 0]]))
    boundary = SimpleNamespace(
        source_node_ids=np.arange(len(points)),
        triangles=lv,
        boundary_group_ids=np.array([2, 0, 0, 0]),
        chamber_ids=np.zeros(len(lv), dtype=int),
        owner_material_ids=np.zeros(len(lv), dtype=int),
        source_triangle_ids=np.arange(len(lv)),
    )
    empty = np.empty((0, 3), dtype=int)
    monkeypatch.setattr(
        geometry, "orifice_ring_connector", lambda *args: (np.zeros(len(lv), bool), empty, empty)
    )
    faces, groups, *_, root, provenance = geometry._orifice_left_parts(
        boundary,
        points,
        empty,
        np.empty(0, dtype=int),
        np.concatenate((wall, ostium, outlet, inlet)),
        np.array([175, 188, 176, 176, 176, 173]),
        True,
        coupled_lumen=True,
    )
    np.testing.assert_array_equal(faces[groups == 2], outlet)
    np.testing.assert_array_equal(root, np.concatenate((wall, ostium, outlet, inlet[:, ::-1])))
    assert provenance["native_coupled_surface"]

    fan = np.concatenate((wall, ostium, [[1, 2, 3]], inlet[:, ::-1]))
    moved = points.copy()
    moved[4] += 0.002

    def volume(p, triangles):
        centers, vectors, _ = geometry._triangles(p, triangles)
        return np.einsum("ij,ij->", centers, vectors) * 1e6 / 3

    assert abs(volume(points, root) - volume(moved, root)) > 0.01
    assert volume(points, fan) == volume(moved, fan)


def _replay(run, case, boundary):
    from cardioforger.flow.connected_flow_geometry import prepare_connected_replay

    return prepare_connected_replay(
        run.resolve(), case_path=case, boundary_path=boundary, validate=False
    )
