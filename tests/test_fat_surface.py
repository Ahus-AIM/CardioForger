import numpy as np

from cardioforger.components.ct_mesh import fat_surface as FS


def _grid_sheet(n=30, h=1.0):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    x = np.c_[i.ravel() * h, j.ravel() * h, np.zeros(n * n)]
    v = (i * n + j)[:-1, :-1].ravel()
    f = np.vstack([np.c_[v, v + n, v + 1], np.c_[v + 1, v + n, v + n + 1]])
    return x, f


def test_closing_fills_narrow_gap_and_opening_removes_tongue():
    x, f = _grid_sheet()
    c = x[f].mean(1)
    g = FS.face_graph(x, f)
    strips = ((c[:, 0] > 5) & (c[:, 0] < 13)) | ((c[:, 0] > 14) & (c[:, 0] < 22))
    closed = FS.morph_close_open(g, strips, np.ones(len(f), bool), 2.0, 0.0)
    assert closed[(c[:, 0] > 13) & (c[:, 0] < 14) & (c[:, 1] > 5) & (c[:, 1] < 25)].all()
    tongue = (c[:, 0] > 5) & (c[:, 0] < 20) | ((c[:, 1] > 10) & (c[:, 1] < 11) & (c[:, 0] < 27))
    opened = FS.morph_close_open(g, tongue, np.ones(len(f), bool), 0.0, 2.0)
    assert not opened[(c[:, 0] > 24) & (c[:, 1] > 10) & (c[:, 1] < 11)].any()


def test_footprint_metrics_and_ears():
    x, f = _grid_sheet()
    c = x[f].mean(1)
    cov = (c[:, 0] > 5) & (c[:, 0] < 20) & (c[:, 1] > 5) & (c[:, 1] < 20)
    ear = np.zeros(len(f), bool)
    ear[np.argmin(np.linalg.norm(c - [20.3, 12.3, 0], axis=1))] = True
    m0 = FS.footprint_metrics(x, f, cov | ear)
    clean = FS.remove_ears(f, cov | ear, np.ones(len(f), bool))
    m1 = FS.footprint_metrics(x, f, clean)
    assert m1["islands"] == 1 and m1["pinch_vertices"] == 0
    assert m1["rim_mm"] <= m0["rim_mm"]


def _two_tet_mesh():
    """Two tets sharing a face; the second tet belongs to the coronary group 'CS'."""
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 1e-3
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return {
        "nodes": nodes,
        "cells": cells,
        "groups": np.array(["heart", "CS"]),
        "labels": np.array([32, 40]),
        # cell-less cap triangle on the stub's nodes 2, 3, 4; one cell-less triangle on the heart
        "triangles": np.array([[2, 3, 4], [0, 1, 2]]),
        "surface_ids": np.array([187, 176]),
    }


def test_coronary_group_helpers_select_stub_cells_faces_and_cap_ring(monkeypatch):
    from cardioforger.components.ct_mesh import joint_remesh as J

    m = _two_tet_mesh()
    assert FS.coronary_group_cells(m, ("CS",)).tolist() == [False, True]
    assert not FS.coronary_group_cells(m, ()).any()
    b, own = J.boundary_faces(m["cells"])
    f = b[own == 1]  # the stub's exterior faces
    assert FS.coronary_stub_faces(m, f, ("CS",)).all()
    assert not FS.coronary_stub_faces(m, b[own == 0], ("CS",)).any()
    monkeypatch.setattr(J, "constraints", lambda mesh: {"on_face": np.array([False, False])})
    assert FS.coronary_stub_end_nodes(m, ("CS",)).tolist() == [2, 3, 4]
    assert len(FS.coronary_stub_end_nodes(m, ())) == 0


def test_stub_end_clearance_is_one_median_wall_edge_unless_overridden():
    x = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0], [3, 4, 0]], float)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    edges = [3.0, 4.0, 5.0, 4.0, 3.0, 5.0]  # (0,1) (1,2) (2,0) (1,3) (3,2) (2,1)
    assert abs(FS.stub_end_clearance(x, faces) - float(np.median(edges))) < 1e-9
    assert FS.stub_end_clearance(x, faces, 2.0) == 2.0


def test_allowed_faces_clear_only_the_stub_wall_near_its_cap_ring(monkeypatch):
    from cardioforger.components.ct_mesh import joint_remesh as J

    m = _two_tet_mesh()
    monkeypatch.setattr(J, "vessel_end_rings", lambda mesh: [np.array([0])])
    monkeypatch.setattr(FS, "coronary_stub_end_nodes", lambda mesh, groups: np.array([4]))
    b, own = J.boundary_faces(m["cells"])
    stub = own == 1
    f = b
    owner = m["labels"][own]
    lum = np.zeros(0, np.int64)
    x = m["nodes"] * 1e3
    near = np.linalg.norm(x[b].mean(1) - x[4], axis=1)
    big = FS.FatSurfaceParameters(end_exclusion_mm=0.0, stub_end_clearance_mm=near[stub].max() + 1)
    none = FS.FatSurfaceParameters(end_exclusion_mm=0.0, stub_end_clearance_mm=0.0)
    tree = np.array([[0.5, 0.5, 0.5]])
    ok_big = FS.allowed_faces(m, f, owner, lum, tree, big)
    ok_none = FS.allowed_faces(m, f, owner, lum, tree, none)
    assert not ok_big[stub].any() and ok_none[stub].all()  # stub faces: wall rule does not apply
    assert np.array_equal(ok_big[~stub], ok_none[~stub])  # other faces unaffected by the clearance
    # Vessel-end flags can include vertices away from the ring center.
    m["vessel_end_nodes"] = np.array([4])
    fixed = FS.allowed_faces(m, f, owner, lum, tree, none)
    np.testing.assert_array_equal(fixed, ok_none & ~(f == 4).any(1))
