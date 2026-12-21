"""Report-only fat gate additions: the stub cap check and the tree coverage block."""

import numpy as np
import pytest

pytest.importorskip("pyvista")
from cardioforger.components.ct_mesh import fat_gate_report as GR


def test_coverage_limits_defaults_are_the_agreed_initial_values():
    lim = GR.CoverageLimits()
    assert lim.judged_share_min == 0.85
    assert lim.floating_share_max_arterial == 0.01
    assert lim.floating_share_max_venous == 0.12
    assert lim.inside_centres_max == 0


def _cube_heart():
    # two tets sharing a face form a small heart
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 10
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return {"nodes": nodes * 1e-3, "cells": cells}


def test_inside_and_floating_centres_are_not_judged_and_never_covered(tmp_path):
    m = _cube_heart()
    x = m["nodes"] * 1e3
    inside_c = x[0] + 0.1 * (x[[1, 2, 3]].mean(0) - x[0])
    seated_c = np.array([-0.6, 3.0, 3.0])
    floating_c = np.array([-20.0, 3.0, 3.0])
    pts = np.array([inside_c, seated_c, floating_c])
    for nm in ("arterial", "venous"):
        np.savez(tmp_path / f"{nm}-graph.npz", points=pts, radius=np.full(3, 0.6))
    # fat: one tet wrapped around the seated center
    around = np.array([[-1.5, -1.5, -1.5], [1.5, -1.5, -1.5], [0, 1.5, -1.5], [0, 0, 1.5]])
    P = np.vstack([x, seated_c + around])
    FT = np.array([[5, 6, 7, 8]])
    rep = GR.tree_coverage(m, P, FT, str(tmp_path))
    t = rep["trees"]["arterial"]
    assert t["centres"] == 3 and t["inside_heart_tets"] == 1 and t["floating"] == 1
    assert t["judged"] == 1 and abs(t["judged_share"] - 1 / 3) < 1e-9
    assert t["in_fat_seated"] == 1.0
    assert t["result"] == "not assessable"  # judged share below 85%, never a pass
    assert rep["result"] == "not assessable" and rep["report_only"]
    assert t["in_tissue_all"] == pytest.approx(1 / 3)  # reported apart from in-fat
    assert t["in_fat_all"] == pytest.approx(1 / 3)


def test_stub_cap_check_flags_fat_in_the_continuation_and_on_the_cap(monkeypatch):
    m = _cube_heart()
    FS = GR.FS
    monkeypatch.setattr(FS, "coronary_stub_cap_triangles", lambda mesh, g: np.array([[1, 2, 3]]))
    monkeypatch.setattr(FS, "coronary_stub_end_nodes", lambda mesh, g: np.array([1, 2, 3]))
    monkeypatch.setattr(FS, "coronary_group_cells", lambda mesh, g: np.array([True, False]))
    x = m["nodes"] * 1e3
    c0 = x[[1, 2, 3]].mean(0)
    n = np.cross(x[2] - x[1], x[3] - x[1])
    n = n / np.linalg.norm(n)
    if n @ (c0 - x[0]) < 0:
        n = -n
    away = c0 - 3.0 * n  # inside the stub side, off the continuation
    far = c0 + np.array([60.0, -60.0, 0.0])  # far to the side of the continuation
    off = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    ok = GR.stub_cap_check(
        m, np.vstack([x, away + off, far]), np.array([[5, 6, 7, 8]]), clearance_mm=3.0
    )
    assert ok["present"] and ok["fat_tets_on_cap_nodes"] == 0
    assert ok["fat_nodes_in_continuation_closer_than_clearance"] == 0 and ok["pass"]
    # fat well beyond the clearance in the continuation is expected (it encloses the vein)
    deep = c0 + 6.0 * n
    deepc = GR.stub_cap_check(
        m, np.vstack([x, deep + off, deep + 2 * off[0]]), np.array([[5, 6, 7, 8]]), clearance_mm=3.0
    )
    assert deepc["fat_nodes_beyond_cap_plane_in_continuation"] >= 1 and deepc["pass"]
    assert deepc["min_axial_distance_fat_node_in_continuation_mm"] > 3.0
    beyond = c0 + 1.0 * n
    bad = GR.stub_cap_check(
        m,
        np.vstack([x, beyond + off, beyond + 2 * off[0]]),
        np.array([[5, 6, 7, 8]]),
        clearance_mm=3.0,
    )
    assert bad["fat_nodes_beyond_cap_plane_in_continuation"] >= 1
    # fat in the continuation is the designed state (it encloses the vein): reported, not a failure
    assert bad["fat_nodes_in_continuation_closer_than_clearance"] >= 1 and bad["pass"]
    touching = GR.stub_cap_check(m, x, np.array([[0, 1, 2, 3]]), clearance_mm=3.0)
    assert (
        touching["fat_tets_on_cap_nodes"] == 1 and touching["fat_tet_faces_on_cap_triangles"] == 1
    )
    assert not touching["pass"]
